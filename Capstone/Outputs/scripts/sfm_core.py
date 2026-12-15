"""Building blocks for the main stereo-rig reconstruction (reconstruct.py).

Coordinates: every frame's camera = the RECTIFIED LEFT camera of the stereo rig.
Pinhole, no distortion: f, cx, cy from P1; the right camera sits at +B along x.
Pose convention: T_cw (world -> camera), X_c = R X_w + t. Units: millimetres.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components

try:
    import torch
    _DEV = "cuda" if torch.cuda.is_available() else None
except ImportError:  # pragma: no cover
    torch, _DEV = None, None


# ============================================================== stereo features
@dataclass
class FrameFeatures:
    kp: np.ndarray        # (N,2) left rectified pixel
    ur: np.ndarray        # (N,)  right rectified u
    xyz: np.ndarray       # (N,3) camera-frame point (mm)
    desc: np.ndarray      # (N,128) float32 RootSIFT
    epi_ratio: float = 1.0  # fraction of unconstrained L/R matches fitting the vertical model
    n_raw: int = 0
    vcorr: tuple = (0.0, 0.0, 0.0)  # per-pair vertical correction (a, b, c), see fit_vertical


def rootsift(d):
    d = d.astype(np.float32)
    d /= (np.abs(d).sum(1, keepdims=True) + 1e-7)
    return np.sqrt(d)


_SIFT = None


def stereo_features(lr_gray, rr_gray, rig, valid_mask, max_disp=480, min_disp=8, nfeat=5000):
    """SIFT on both rectified images, epipolar-constrained matching, triangulation."""
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=nfeat, contrastThreshold=0.015)
    m8 = valid_mask.astype(np.uint8) * 255
    kl, dl = _SIFT.detectAndCompute(lr_gray, m8)
    kr, dr = _SIFT.detectAndCompute(rr_gray, None)
    if dl is None or dr is None or len(kl) < 20 or len(kr) < 20:
        return None
    pl = np.array([k.pt for k in kl], np.float32)
    pr = np.array([k.pt for k in kr], np.float32)
    dl, dr = rootsift(dl), rootsift(dr)
    D = pairwise_dist(dl, dr)
    # (a) unconstrained ratio-test matches -> per-pair vertical misalignment model.
    #     The rig mount shifted between a few states during capture; a small relative
    #     rotation shows up as dy = a + b*x + c*y. Pairs that do not fit any such model
    #     (images exposed at different rig positions) get a low inlier ratio and are rejected.
    o = np.argsort(D, axis=1)[:, :2]
    best, second = D[np.arange(len(D)), o[:, 0]], D[np.arange(len(D)), o[:, 1]]
    good = best < 0.75 * second
    coef, epi_ratio = fit_vertical(pl[good], pr[o[good, 0]], rig)
    pr = pr.copy()
    pr[:, 1] += vertical_model(coef, pr[:, 0], pr[:, 1], rig)
    # (b) epipolar-constrained matching for triangulation
    dyM = np.abs(pl[:, None, 1] - pr[None, :, 1])
    dispM = pl[:, None, 0] - pr[None, :, 0]
    allowed = (dyM < 1.5) & (dispM > min_disp) & (dispM < max_disp)
    Dm = np.where(allowed, D, np.inf)
    o = np.argsort(Dm, axis=1)[:, :2]
    b1 = Dm[np.arange(len(Dm)), o[:, 0]]
    b2 = Dm[np.arange(len(Dm)), o[:, 1]]
    ok = np.isfinite(b1) & (b1 < 0.8 * b2)
    # mutual consistency (right->left)
    rbest = np.argmin(Dm, axis=0)
    ok &= rbest[o[:, 0]] == np.arange(len(Dm))
    il = np.nonzero(ok)[0]
    ir = o[il, 0]
    disp = pl[il, 0] - pr[ir, 0]
    Z = rig.f * rig.baseline_mm / disp
    X = (pl[il, 0] - rig.cx) * Z / rig.f
    Y = (pl[il, 1] - rig.cy) * Z / rig.f
    return FrameFeatures(kp=pl[il], ur=pr[ir, 0], xyz=np.stack([X, Y, Z], 1),
                         desc=dl[il], epi_ratio=epi_ratio, n_raw=len(kl), vcorr=tuple(coef))


def vertical_model(coef, x, y, rig):
    a, b, c = coef
    return a + b * (x - rig.cx) / 1000.0 + c * (y - rig.cy) / 1000.0


def fit_vertical(pl, pr, rig, iters=400, tol=1.0, seed=0):
    """RANSAC fit of dy = yl - yr = a + b*xr' + c*yr' over L/R matches.
    Returns (coef, inlier_ratio)."""
    if len(pl) < 15:
        return np.zeros(3), 0.0
    dy = pl[:, 1] - pr[:, 1]
    pre = np.abs(dy) < 60
    if pre.sum() < 15:
        return np.zeros(3), 0.0
    A = np.column_stack([np.ones(len(pr)), (pr[:, 0] - rig.cx) / 1000.0, (pr[:, 1] - rig.cy) / 1000.0])
    rng = np.random.default_rng(seed)
    idx = np.nonzero(pre)[0]
    best = None
    for _ in range(iters):
        s = rng.choice(idx, 3, replace=False)
        try:
            c = np.linalg.solve(A[s], dy[s])
        except np.linalg.LinAlgError:
            continue
        if abs(c[1]) > 30 or abs(c[2]) > 30:
            continue
        inl = np.abs(A @ c - dy) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 10:
        return np.zeros(3), 0.0
    c = np.linalg.lstsq(A[best], dy[best], rcond=None)[0]
    inl = np.abs(A @ c - dy) < tol
    return c, float(inl.sum() / len(pl))


def correct_right_image(rr, coef, rig):
    """Warp the rectified right image so its rows line up with the left image."""
    if np.allclose(coef, 0):
        return rr
    h, w = rr.shape[:2]
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    my = y - vertical_model(coef, x, y, rig).astype(np.float32)
    return cv2.remap(rr, x, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def pairwise_dist(a, b):
    """Euclidean distance matrix; GPU if available."""
    if torch is not None and _DEV:
        ta = torch.from_numpy(a).to(_DEV)
        tb = torch.from_numpy(b).to(_DEV)
        return torch.cdist(ta, tb).cpu().numpy()
    aa = (a * a).sum(1)[:, None]
    bb = (b * b).sum(1)[None]
    return np.sqrt(np.maximum(aa + bb - 2 * a @ b.T, 0))


def match_desc(da, db, ratio=0.8):
    D = pairwise_dist(da, db)
    if D.shape[0] < 2 or D.shape[1] < 2:
        return np.zeros((0, 2), int)
    o = np.argpartition(D, 1, axis=1)[:, :2]
    d0, d1 = D[np.arange(len(D)), o[:, 0]], D[np.arange(len(D)), o[:, 1]]
    first = np.where(d0 <= d1, o[:, 0], o[:, 1])
    ratio_ok = np.minimum(d0, d1) < ratio * np.maximum(d0, d1)
    back = np.argmin(D, axis=0)
    mutual = back[first] == np.arange(len(D))
    ia = np.nonzero(ratio_ok & mutual)[0]
    return np.stack([ia, first[ia]], 1)


# ======================================================= relative pose (PnP)
@dataclass
class Edge:
    i: int
    j: int
    R: np.ndarray   # X_j = R X_i + t
    t: np.ndarray
    matches: np.ndarray  # (M,2) inlier kp indices (in i, in j)


def relative_pose(fi: FrameFeatures, fj: FrameFeatures, K, min_inliers=30, reproj=2.0):
    m = match_desc(fi.desc, fj.desc)
    if len(m) < min_inliers:
        return None
    obj = fi.xyz[m[:, 0]].astype(np.float64)
    img = fj.kp[m[:, 1]].astype(np.float64)
    ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, K, None, iterationsCount=2000,
                                         reprojectionError=reproj, confidence=0.999,
                                         flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < min_inliers:
        return None
    inl = inl.ravel()
    rv, tv = cv2.solvePnPRefineLM(obj[inl], img[inl], K, None, rv, tv)
    R = cv2.Rodrigues(rv)[0]
    t = tv.ravel()
    # 3D-3D consistency (stereo depth in j must agree with transformed i)
    Xi = obj[inl] @ R.T + t
    Xj = fj.xyz[m[inl, 1]]
    err = np.linalg.norm(Xi - Xj, axis=1) / Xj[:, 2]
    good = err < 0.03
    if good.sum() < min_inliers:
        return None
    return R, t, m[inl[good]]


# ===================================================== retrieval (bag of words)
def build_vocab(descs, k=1024, sample=120000, seed=0):
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)                     # cv2.kmeans has its own RNG: deterministic retrieval
    allD = np.concatenate(descs)
    if len(allD) > sample:
        allD = allD[rng.choice(len(allD), sample, replace=False)]
    k = min(k, max(16, len(allD) // 20))
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 15, 1e-3)
    _, _, centers = cv2.kmeans(allD.astype(np.float32), k, None, crit, 1, cv2.KMEANS_PP_CENTERS)
    return centers


def bow_vectors(descs, centers):
    k = len(centers)
    H = np.zeros((len(descs), k), np.float32)
    for n, d in enumerate(descs):
        w = np.argmin(pairwise_dist(d, centers), axis=1)
        H[n] = np.bincount(w, minlength=k)
    df = (H > 0).sum(0)
    idf = np.log(len(descs) / (df + 1.0))
    H = H * idf
    H /= np.linalg.norm(H, axis=1, keepdims=True) + 1e-9
    return H


# ======================================================== pose initialisation
def init_poses(n, edges, weight=None):
    """Maximum spanning tree (by inlier count, or weight(edge)) in the largest connected component."""
    W = lil_matrix((n, n))
    emap = {}
    for e in edges:
        w = -float(len(e.matches) if weight is None else weight(e))  # negative -> minimum spanning tree = maximum weights
        W[e.i, e.j] = w
        emap[(e.i, e.j)] = e
    A = csr_matrix(W)
    ncomp, labels = connected_components(A, directed=False)
    big = np.argmax(np.bincount(labels))
    comp = np.nonzero(labels == big)[0]
    T = minimum_spanning_tree(A).tocoo()
    adj = {}
    for a, b in zip(T.row, T.col):
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    root = comp[0]
    Rw = {root: np.eye(3)}
    tw = {root: np.zeros(3)}
    stack = [root]
    while stack:
        a = stack.pop()
        for b in adj.get(a, []):
            if b in Rw:
                continue
            if (a, b) in emap:          # X_b = R X_a + t
                e = emap[(a, b)]
                R, t = e.R, e.t
            else:                       # edge stored as (b,a): invert
                e = emap[(b, a)]
                R, t = e.R.T, -e.R.T @ e.t
            Rw[b] = R @ Rw[a]
            tw[b] = R @ tw[a] + t
            stack.append(b)
    return Rw, tw, labels, big


# =============================================================== tracks
def build_tracks(feats, edges, frames_ok, max_per_frame=600):
    offs = np.cumsum([0] + [len(f.kp) if f is not None else 0 for f in feats])
    parent = np.arange(offs[-1])

    def find(x):
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
        return r

    for e in edges:
        if e.i not in frames_ok or e.j not in frames_ok:
            continue
        for a, b in e.matches:
            ra, rb = find(offs[e.i] + a), find(offs[e.j] + b)
            if ra != rb:
                parent[ra] = rb
    roots = np.array([find(x) for x in range(offs[-1])])
    frame_of = np.searchsorted(offs, np.arange(offs[-1]), side="right") - 1
    order = np.argsort(roots, kind="stable")
    r_sorted = roots[order]
    splits = np.nonzero(np.diff(r_sorted))[0] + 1
    tracks = []
    for grp in np.split(order, splits):
        if len(grp) < 2:
            continue
        fr = frame_of[grp]
        if len(np.unique(fr)) != len(fr):   # inconsistent (two kps same frame)
            continue
        if not all(f in frames_ok for f in fr):
            continue
        tracks.append([(int(f), int(g - offs[f])) for f, g in zip(fr, grp)])
    # keep the longest tracks first, cap per frame
    tracks.sort(key=len, reverse=True)
    count = {}
    kept = []
    for tr in tracks:
        if all(count.get(f, 0) >= max_per_frame for f, _ in tr):
            continue
        kept.append(tr)
        for f, _ in tr:
            count[f] = count.get(f, 0) + 1
    return kept


# ======================================================= bundle adjustment
def rodrigues_batch(rv):
    th = np.linalg.norm(rv, axis=1, keepdims=True)
    small = th < 1e-12
    k = rv / np.where(small, 1, th)
    K = np.zeros((len(rv), 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -k[:, 2], k[:, 1]
    K[:, 1, 0], K[:, 1, 2] = k[:, 2], -k[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -k[:, 1], k[:, 0]
    s, c = np.sin(th)[:, :, None], np.cos(th)[:, :, None]
    R = np.eye(3)[None] + s * K + (1 - c) * K @ K
    return R


def rotate(rv, X):
    """Rotate points X (N,3) by rotation vectors rv (N,3) - Rodrigues formula."""
    th = np.linalg.norm(rv, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(th > 1e-12, rv / th, 0)
    c, s = np.cos(th), np.sin(th)
    return X * c + np.cross(k, X) * s + k * (np.sum(k * X, axis=1, keepdims=True)) * (1 - c)


def bundle_adjust(Rw, tw, feats, tracks, rig, fixed_frame, loss_scale=1.0, max_nfev=60,
                  verbose=True, estimate_doffs=True, doffs0=0.0, groups=None, rot_priors=None):
    """Stereo bundle adjustment over rig poses and 3D points.
    Residuals per observation: (uL, vL, uR) reprojection in rectified pixels.
    If estimate_doffs, one extra global unknown: a constant offset of all measured
    disparities (equivalent to a small yaw change of the rig after calibration).
    Observable because a disparity offset distorts depth non-uniformly (relative error
    doffs/d), which is inconsistent with the rigid scene seen from different distances.
    groups: optional {frame: group id}; one offset per group (rig mount states).
    rot_priors: optional {frame: (u_c, sigma_up_rad, h_c or None, sigma_man_rad)} - measured up
    direction and a wall direction in camera coordinates (structure_prior); residuals ask the
    world image of u_c to be +z and of h_c to lie on the x or y axis (period 90 deg)."""
    frames = sorted(Rw)
    fidx = {f: n for n, f in enumerate(frames)}
    var_frames = [f for f in frames if f != fixed_frame]
    vidx = {f: n for n, f in enumerate(var_frames)}
    nF = len(var_frames)
    # initial points: average of member stereo points transformed to world
    P0 = np.zeros((len(tracks), 3))
    obs_f, obs_p, obs_uv = [], [], []
    for p, tr in enumerate(tracks):
        Xs = []
        for f, k in tr:
            Xc = feats[f].xyz[k]
            Xs.append(Rw[f].T @ (Xc - tw[f]))
            obs_f.append(f)
            obs_p.append(p)
            obs_uv.append((feats[f].kp[k, 0], feats[f].kp[k, 1], feats[f].ur[k]))
        P0[p] = np.median(Xs, axis=0)
    obs_f = np.array(obs_f)
    obs_p = np.array(obs_p)
    obs_uv = np.array(obs_uv)
    f, cx, cy, B = rig.f, rig.cx, rig.cy, rig.baseline_mm
    rv0 = np.array([cv2.Rodrigues(Rw[fr])[0].ravel() for fr in frames])
    t0 = np.array([tw[fr] for fr in frames])
    fixed_rv, fixed_t = rv0[fidx[fixed_frame]], t0[fidx[fixed_frame]]
    gid_of = (lambda fr: groups.get(fr, 0)) if groups else (lambda fr: 0)
    G = (max(groups.values()) + 1) if groups else 1
    d0 = np.broadcast_to(np.asarray(doffs0, float), (G,)).copy() if np.ndim(doffs0) else np.full(G, doffs0)
    x0 = np.concatenate([np.hstack([rv0[[fidx[v] for v in var_frames]],
                                    t0[[fidx[v] for v in var_frames]]]).ravel(), P0.ravel(),
                         d0 if estimate_doffs else []])
    nP = len(tracks)
    obs_g = np.array([gid_of(fr) for fr in obs_f])
    ovar = np.array([vidx.get(fr, -1) for fr in obs_f])

    def residuals(x):
        cam = x[:6 * nF].reshape(nF, 6)
        pts = x[6 * nF:6 * nF + 3 * nP].reshape(-1, 3)
        dof = (x[len(x) - G:] if estimate_doffs else d0)[obs_g]
        rv = np.where(ovar[:, None] >= 0, cam[np.maximum(ovar, 0), :3], fixed_rv)
        tt = np.where(ovar[:, None] >= 0, cam[np.maximum(ovar, 0), 3:], fixed_t)
        Xc = rotate(rv, pts[obs_p]) + tt
        z = np.maximum(Xc[:, 2], 1.0)
        uL = f * Xc[:, 0] / z + cx
        vL = f * Xc[:, 1] / z + cy
        uR = f * (Xc[:, 0] - B) / z + cx - dof
        r = np.column_stack([uL - obs_uv[:, 0], vL - obs_uv[:, 1], uR - obs_uv[:, 2]]).ravel()
        if npr:
            rvp = np.where(pr_var[:, None] >= 0, cam[np.maximum(pr_var, 0), :3], fixed_rv)
            uw = rotate(-rvp, pr_u)                       # R^T u : world image of the measured up
            res_up = (uw[:, :2] / pr_su[:, None]).ravel()
            hw = rotate(-rvp, pr_h)
            az = np.arctan2(hw[:, 1], hw[:, 0])
            res_m = np.column_stack([np.sin(4 * az) / 4 / pr_sm, hw[:, 2] / pr_sm]) * pr_hm[:, None]
            r = np.concatenate([r, res_up, res_m.ravel()])
        return r

    # rotation priors (one block of 4 residuals per frame with a prior)
    pl = [(f_, v) for f_, v in (rot_priors or {}).items() if f_ in fidx]
    npr = len(pl)
    if npr:
        pr_var = np.array([vidx.get(f_, -1) for f_, _ in pl])
        pr_u = np.array([v[0] for _, v in pl], float)
        pr_su = np.array([v[1] for _, v in pl], float)
        pr_h = np.array([v[2] if v[2] is not None else np.array([1.0, 0, 0]) for _, v in pl], float)
        pr_sm = np.array([v[3] for _, v in pl], float)
        pr_hm = np.array([1.0 if v[2] is not None else 0.0 for _, v in pl])
    m = len(obs_f) * 3 + 4 * npr
    rows = np.arange(len(obs_f))
    sel = ovar >= 0
    rr, cc = [], []
    for r in range(3):
        for c in range(6):
            rr.append(3 * rows[sel] + r)
            cc.append(6 * ovar[sel] + c)
        for c in range(3):
            rr.append(3 * rows + r)
            cc.append(6 * nF + 3 * obs_p + c)
    from scipy.sparse import coo_matrix
    if estimate_doffs:
        rr.append(3 * rows + 2)
        cc.append(len(x0) - G + obs_g)
    if npr:
        base = len(obs_f) * 3
        for k_, vv in enumerate(pr_var):
            if vv < 0:
                continue
            for q in range(2):
                rr.append(np.full(3, base + 2 * k_ + q))
                cc.append(6 * vv + np.arange(3))
            for q in range(2):
                rr.append(np.full(3, base + 2 * npr + 2 * k_ + q))
                cc.append(6 * vv + np.arange(3))
    rr, cc = np.concatenate(rr), np.concatenate(cc)
    S = coo_matrix((np.ones(len(rr), np.uint8), (rr, cc)), shape=(m, len(x0))).tocsr()
    t_start = time.time()
    r0 = residuals(x0)
    res = least_squares(residuals, x0, jac_sparsity=S, loss="huber", f_scale=loss_scale,
                        x_scale="jac", method="trf", tr_solver="lsmr", max_nfev=max_nfev,
                        verbose=0)
    r1 = res.fun[:len(obs_f) * 3].reshape(-1, 3)
    if verbose:
        print(f"  BA: {len(var_frames)+1} frames, {len(tracks)} points, {len(obs_f)} obs; "
              f"median |res| {np.median(np.abs(r0[:len(obs_f) * 3])):.3f} -> {np.median(np.abs(r1)):.3f} px "
              f"({time.time()-t_start:.0f}s, {res.nfev} evals)")
    cam = res.x[:6 * nF].reshape(nF, 6)
    Rn, tn = {fixed_frame: Rw[fixed_frame]}, {fixed_frame: tw[fixed_frame]}
    for v, n in vidx.items():
        Rn[v] = cv2.Rodrigues(cam[n, :3])[0]
        tn[v] = cam[n, 3:]
    pts = res.x[6 * nF:6 * nF + 3 * nP].reshape(-1, 3)
    obs_err = np.linalg.norm(r1, axis=1)
    doffs = res.x[len(res.x) - G:].copy() if estimate_doffs else d0
    if verbose and estimate_doffs:
        print(f"  BA disparity offset per rig state: {np.round(doffs, 3)} px")
    grad = np.asarray(res.grad)[len(res.x) - G:].copy() if estimate_doffs else np.zeros(G)
    return Rn, tn, pts, dict(obs_f=obs_f, obs_p=obs_p, obs_err=obs_err, doffs=doffs, doffs_grad=grad,
                             cost=float(res.cost))


def bundle_adjust_offsets(Rw, tw, feats, tracks, rig, fixed_frame, groups, doffs0=None, max_nfev=60,
                          outer=8, max_step=1.5, tol=0.03, verbose=True, rot_priors=None):
    """Bundle adjustment with one disparity offset per group (rig mount state), estimated reliably.

    least_squares does not move the offset parameters inside the joint problem: its termination
    tests compare the step with the norm of ALL parameters (dominated by thousands of point
    coordinates in mm), so it stops while the few offsets are still far from optimal (verified:
    started at +2 px they stayed at exactly +2 px although the cost fell by ~1e4 towards +1 px).
    Here the offsets are updated in an outer loop instead: each inner BA reports the cost gradient
    for every offset at its optimum (envelope theorem = gradient of the profile cost); a per-group
    secant (Newton) step moves the offsets; repeated until the largest change is < tol px."""
    G = max(groups.values()) + 1
    d = np.zeros(G) if doffs0 is None else np.asarray(doffs0, float).copy()
    prev_d, prev_g = None, None
    hist = []
    for it in range(outer):
        Rw, tw, pts, info = bundle_adjust(Rw, tw, feats, tracks, rig, fixed_frame, max_nfev=max_nfev,
                                          verbose=False, estimate_doffs=True, doffs0=d, groups=groups,
                                          rot_priors=rot_priors)
        g = info["doffs_grad"]
        hist.append((d.copy(), info["cost"]))
        if prev_d is None:
            step = -np.sign(g) * 0.5 * (np.abs(g) > 1e-6)
        else:
            dd, dg = d - prev_d, g - prev_g
            with np.errstate(divide="ignore", invalid="ignore"):
                h = np.where(np.abs(dd) > 1e-9, dg / dd, np.nan)
            step = np.where(np.isfinite(h) & (h > 0), -g / h, -np.sign(g) * 0.5)
        step = np.clip(step, -max_step, max_step)
        if verbose:
            print(f"  offset iteration {it}: cost {info['cost']:.1f}, offsets {np.round(d, 2)} px")
        prev_d, prev_g = d.copy(), g.copy()
        if np.max(np.abs(step)) < tol and it > 0:
            break
        d = d + step
    info["doffs"] = d if np.max(np.abs(step)) >= tol else prev_d
    info["offset_history"] = hist
    if not np.allclose(info["doffs"], hist[-1][0]):
        Rw, tw, pts, info2 = bundle_adjust(Rw, tw, feats, tracks, rig, fixed_frame, max_nfev=max_nfev,
                                           verbose=False, estimate_doffs=True, doffs0=info["doffs"], groups=groups)
        info2["offset_history"] = hist
        info = info2
    return Rw, tw, pts, info


# ============================================================ fusion helpers
def up_vector(Rw):
    """World 'up' from camera orientations. The rig is held without roll, so every camera's
    x-axis is horizontal: up = direction most perpendicular to all x-axes (smallest
    eigenvector). Pitch (looking down at the object) does not bias this. Sign from the
    cameras' -Y axes."""
    xs = np.array([R.T @ np.array([1.0, 0.0, 0.0]) for R in Rw.values()])
    ups = np.array([R.T @ np.array([0.0, -1.0, 0.0]) for R in Rw.values()])
    w, V = np.linalg.eigh(xs.T @ xs)
    u = V[:, 0]
    if w[1] < 1e-3 * w[2]:  # all cameras parallel -> fall back to mean -Y
        u = ups.mean(0)
    if u @ ups.mean(0) < 0:
        u = -u
    return u / np.linalg.norm(u)


def refine_up_with_ground(pts, up, max_angle_deg=25, dist_mm=15, sample=400000, seed=0):
    """Refine 'up' with the ground plane: among large planes whose normal is within
    max_angle of up, take the lowest. Returns (up, info)."""
    import open3d as o3d
    rng = np.random.default_rng(seed)
    P = pts if len(pts) <= sample else pts[rng.choice(len(pts), sample, replace=False)]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    best = None
    for _ in range(6):
        if len(pc.points) < 2000:
            break
        (a, b, c, d), inl = pc.segment_plane(dist_mm, 3, 2000)
        n = np.array([a, b, c])
        if n @ up < 0:
            n, d = -n, -d
        ang = np.degrees(np.arccos(np.clip(n @ up, -1, 1)))
        if ang < max_angle_deg and len(inl) > 0.03 * len(P):
            h = -d  # plane height along n
            if best is None or h < best[1]:
                best = (n, h, len(inl), ang)
        pc = pc.select_by_index(inl, invert=True)
    if best is None:
        return up, dict(ground_found=False)
    return best[0], dict(ground_found=True, ground_points=best[2], correction_deg=best[3])


def align_up_rotation(up):
    """Rotation taking 'up' to +Z."""
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(up, z)
    s, c = np.linalg.norm(v), up @ z
    if s < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1, -1, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)


# ============================================================ point fusion
class PointFusion:
    """Multi-view voxel fusion of dense stereo points (replacement for TSDF).

    Each voxel accumulates a depth-weighted centroid, colour and the summed viewing
    direction. A voxel is kept only if seen in >= min_frames different frames, which removes
    most single-view stereo errors. Weight = (1000/Z)^2: closer views are more accurate
    (stereo depth noise grows with Z^2)."""

    def __init__(self, voxel_mm, support_mm=None):
        """support_mm: optional coarser cell for the multi-view check. A fine voxel is then kept when
        >= min_frames frames put surface in the same support cell (tolerates stereo noise larger
        than the fine voxel), instead of requiring several frames in the same fine voxel."""
        self.v = float(voxel_mm)
        self.sv = float(support_mm) if support_mm else None
        self.buf = []
        self.state = None
        self.sbuf = []

    @staticmethod
    def _key(k):
        k = k + (1 << 20)
        return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]

    def add(self, pts, rgb, cam_center):
        if len(pts) == 0:
            return
        k = np.floor(pts / self.v).astype(np.int64)
        key = self._key(k)
        z = np.linalg.norm(pts - cam_center, axis=1)
        w = (1000.0 / np.maximum(z, 100.0)) ** 2
        view = (cam_center - pts) / z[:, None]
        uniq, inv = np.unique(key, return_inverse=True)
        n = len(uniq)
        acc = np.zeros((n, 11))
        np.add.at(acc[:, 0], inv, w)
        for c in range(3):
            acc[:, 1 + c] = np.bincount(inv, w * pts[:, c], n)
            acc[:, 4 + c] = np.bincount(inv, w * rgb[:, c], n)
            acc[:, 7 + c] = np.bincount(inv, view[:, c], n)
        acc[:, 10] = 1.0  # one frame
        self.buf.append((uniq, acc))
        if self.sv:
            self.sbuf.append(np.unique(self._key(np.floor(pts / self.sv).astype(np.int64))))
        if sum(len(b[0]) for b in self.buf) > 8_000_000:
            self._reduce()

    def _reduce(self):
        parts = self.buf + ([self.state] if self.state is not None else [])
        keys = np.concatenate([p[0] for p in parts])
        accs = np.concatenate([p[1] for p in parts])
        uniq, inv = np.unique(keys, return_inverse=True)
        out = np.zeros((len(uniq), accs.shape[1]))
        for c in range(accs.shape[1]):
            out[:, c] = np.bincount(inv, accs[:, c], len(uniq))
        self.state = (uniq, out)
        self.buf = []

    def result(self, min_frames=2):
        self._reduce()
        _, a = self.state
        if self.sv:
            sk, sc_ = np.unique(np.concatenate(self.sbuf), return_counts=True)   # frames per support cell
            c = a[:, 1:4] / a[:, [0]]
            ck = self._key(np.floor(c / self.sv).astype(np.int64))
            pos = np.clip(np.searchsorted(sk, ck), 0, len(sk) - 1)
            n = np.where(sk[pos] == ck, sc_[pos], 0)
            keep = n >= min_frames
        else:
            keep = a[:, 10] >= min_frames
        a = a[keep]
        pts = a[:, 1:4] / a[:, [0]]
        rgb = np.clip(a[:, 4:7] / a[:, [0]], 0, 255)
        view = a[:, 7:10]
        view /= np.linalg.norm(view, axis=1, keepdims=True) + 1e-12
        return pts, rgb, view, a[:, 10]


def pose_graph(Rw, tw, edges, fixed_frame, rot_sigma_deg=0.5, trans_rel=0.01, trans_min_mm=20.0, loss_scale=3.0,
               max_nfev=200, verbose=True):
    """Pose-graph optimisation: poses only, one relative-pose residual per link (X_j = R X_i + t).

    Used before the bundle adjustment: an initial spanning tree carries the full open-loop drift,
    and loop closures then look like outliers to a robust BA (their reprojection errors are tens of
    pixels), so the loop never closes. The pose graph spreads the loop error along the chain first.
    Residuals are whitened: rotation by rot_sigma_deg, translation by max(trans_min_mm,
    trans_rel * depth); Cauchy loss so the occasional wrong link cannot dominate."""
    from scipy.sparse import lil_matrix
    frames = sorted(Rw)
    var = [f for f in frames if f != fixed_frame]
    vidx = {f: n for n, f in enumerate(var)}
    E = [e for e in edges if e.i in Rw and e.j in Rw]
    x0 = np.concatenate([np.r_[cv2.Rodrigues(Rw[f])[0].ravel(), tw[f]] for f in var])
    fixR = cv2.Rodrigues(Rw[fixed_frame])[0].ravel()
    fixt = tw[fixed_frame]
    sr = np.radians(rot_sigma_deg)
    st = np.array([max(trans_min_mm, trans_rel * getattr(e, "depth_mm", 5000.0)) for e in E])
    eR = np.array([cv2.Rodrigues(e.R)[0].ravel() for e in E])
    et = np.array([e.t for e in E])
    ii = np.array([vidx.get(e.i, -1) for e in E])
    jj = np.array([vidx.get(e.j, -1) for e in E])

    def get(x, k):
        cam = x.reshape(-1, 6)
        rv = np.where(k[:, None] >= 0, cam[np.maximum(k, 0), :3], fixR)
        tt = np.where(k[:, None] >= 0, cam[np.maximum(k, 0), 3:], fixt)
        return rv, tt

    def res(x):
        rvi, ti = get(x, ii)
        rvj, tj = get(x, jj)
        # predicted relative pose: R = Rj Ri^T, t = tj - R ti
        out_r, out_t = np.empty((len(E), 3)), np.empty((len(E), 3))
        for n in range(len(E)):
            Ri = cv2.Rodrigues(rvi[n])[0]
            Rj = cv2.Rodrigues(rvj[n])[0]
            Rr = Rj @ Ri.T
            out_r[n] = cv2.Rodrigues(Rr @ cv2.Rodrigues(eR[n])[0].T)[0].ravel() / sr
            out_t[n] = (tj[n] - Rr @ ti[n] - et[n]) / st[n]
        return np.hstack([out_r, out_t]).ravel()

    S = lil_matrix((6 * len(E), len(x0)), dtype=np.uint8)
    for n in range(len(E)):
        for k in (ii[n], jj[n]):
            if k >= 0:
                S[6 * n:6 * n + 6, 6 * k:6 * k + 6] = 1
    r0 = res(x0)
    r = least_squares(res, x0, jac_sparsity=S.tocsr(), loss="cauchy", f_scale=loss_scale, method="trf",
                      x_scale="jac", max_nfev=max_nfev)
    cam = r.x.reshape(-1, 6)
    Rn, tn = {fixed_frame: Rw[fixed_frame]}, {fixed_frame: tw[fixed_frame]}
    for f, n in vidx.items():
        Rn[f] = cv2.Rodrigues(cam[n, :3])[0]
        tn[f] = cam[n, 3:].copy()
    if verbose:
        a0 = np.linalg.norm(r0.reshape(-1, 3), axis=1)
        a1 = np.linalg.norm(r.fun.reshape(-1, 3), axis=1)
        print(f"  pose graph: {len(E)} links, whitened residual median {np.median(a0):.2f} -> {np.median(a1):.2f}, "
              f"90% {np.percentile(a0, 90):.1f} -> {np.percentile(a1, 90):.1f}", flush=True)
    return Rn, tn
