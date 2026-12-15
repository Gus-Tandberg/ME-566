"""SIFT stereo reconstruction, all in one program: checkerboard calibration -> SIFT stereo + frame
matching -> stereo bundle adjustment -> dense SGBM fusion -> cleaned cloud -> mesh -> STL, with the
result measured against the tape-measure ground truth.

    .venv\\Scripts\\python scripts\\sift_pipeline.py                # Data/model -> outputs/11_sift_pipeline/model
    .venv\\Scripts\\python scripts\\sift_pipeline.py --dataset model --out <folder>

    .venv\\Scripts\\python scripts\\sift_pipeline.py --reuse        # reuse cached SIFT features + frame links

Uses numpy, scipy, OpenCV, Open3D and networkx; torch (GPU if available) for descriptor matching and
the TSDF fusion.

Steps
 1. Calibration (Calibrations/Cal 1-5, 10x7 inner corners, 23.38 mm squares; there cam0 = LEFT).
    Corners are cached. Per-camera calibration, then joint stereo calibration with iterative
    rejection of views whose error is > 3x the median. Rectification with zero disparity offset.
 2. Rig on the data: the right camera sat ~0.3 deg differently on the capture day (rectified rows
    ~9 px off). Its rotation is re-estimated from raw L/R SIFT matches of the dataset by minimising the
    epipolar (Sampson) error. This includes the yaw, which is a disparity offset and so sets the depth
    scale (the bundle adjustment in step 5 cannot see it reliably). Baseline length is kept.
 3. Every stereo pair (in Data/*, cam1 = LEFT, cam0 = RIGHT) is rectified. SIFT keypoints (RootSIFT)
    in both images; left/right matches only along the same rectified row (|dy| <= 1.5 px) with a
    ratio test, each giving a metric 3D point. Features are cached (--reuse).
 4. Frame-to-frame: descriptors are matched between all frame pairs (mutual nearest neighbours +
    ratio test), verified by PnP-RANSAC both ways and by agreement of the two frames' stereo depths.
    Initial poses from a maximum spanning tree of the verified links; feature tracks by union-find.
 5. Stereo bundle adjustment (scipy least_squares, sparse, Huber): all poses, all track points and a
    global disparity offset. Links whose matches do not survive the adjustment are removed and the
    adjustment repeated (guards against look-alike siding courses).
 6. Dense SGBM disparity per pair (half resolution, 8-path, left-right checked, range from the pair's
    SIFT matches); frames whose dense disparity does not reproduce their SIFT disparities are skipped.
    Only surface seen by >= --min-views frames is kept (--support-mm cells).
 7. Ground plane (RANSAC) -> z up, ground at z = 0. The object = the connected group above the ground
    nearest the centre of the camera ring, cut to the footprint of its roof.
 8. TSDF fusion (GPU) of the supported depth maps over the object's box: the per-frame depth noise
    averages out into one surface; zero-crossing points with colours and normals.
 9. Poisson mesh, trimmed back to the data, small pieces removed, STL (millimetres).
10. Measurements vs tape: ground to high / low roof edge (roof plane), roof edge length, footprint
    length and width (outside faces, along the wall axes), siding course height (period of the lap
    shadows along each RANSAC wall plane).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
IN = 25.4
BOARD = (10, 7)
SQUARE_MM = 23.38
# tape-measure ground truth (Groundtruth/*.jpg), inches
TRUTH = {
    # 47.625: ground to the high roof edge; 41.5625: ground to the low roof edge; 40: roof edge (front and
    # top photos); 4.0: siding course; footprint (L-shaped, outside corner to corner): 38 long, 25.75 / 26.125
    # wide (two photos, compared with their mean). 14.75, 12.25, 10.5 are faces around the notch.
    "model": {"siding_course": 4.0, "ground_to_roof_top": 47.625, "ground_to_roof_low_edge": 41.5625,
              "roof_long": 40.0, "footprint": (38.0, (25.75 + 26.125) / 2)},
}
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def imread(p, flags=cv2.IMREAD_COLOR):
    d = np.fromfile(str(p), np.uint8)
    return cv2.imdecode(d, flags) if d.size else None


def list_pairs(folder: Path, left: str, right: str):
    """(index, left path, right path) for every capture with both images present and saved OK."""
    ok = {}
    pcsv = folder / "pairs.csv"
    if pcsv.exists():
        for r in csv.DictReader(open(pcsv)):
            if str(r.get("saved_ok", "1")).strip() not in ("1", "True", "true"):
                continue
            if r.get("status", "OK") not in ("OK", "", None):
                continue
            ok.setdefault(int(r["pair"]), set()).add(r["camera_folder"])
    out = []
    for lp in sorted((folder / left).glob("*.png")):
        idx = int(lp.stem.split("_")[-1])
        rp = folder / right / f"{right}_{idx:06d}.png"
        if rp.exists() and (not ok or ok.get(idx, set()) >= {left, right}):
            out.append((idx, lp, rp))
    return out


# ============================================================================ 1. calibration
def _corners(path):
    g = imread(path, cv2.IMREAD_GRAYSCALE)
    ok, c = cv2.findChessboardCornersSB(g, BOARD, cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE |
                                        cv2.CALIB_CB_ACCURACY)
    if not ok:
        ok, c = cv2.findChessboardCorners(g, BOARD, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            return None
        c = cv2.cornerSubPix(g, c, (7, 7), (-1, -1), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6))
    return c.reshape(-1, 2).astype(np.float32)


def calibrate(out: Path):
    cache = out.parent / "calibration_corners.pkl"
    calib_file = out.parent / "stereo_calibration.npz"
    if calib_file.exists():
        C = dict(np.load(calib_file))
        log(f"calibration loaded from {calib_file.name} (stereo RMS {float(C['rms']):.3f} px)")
        return C
    pairs = []
    for s in range(1, 6):
        for idx, lp, rp in list_pairs(ROOT / "Calibrations" / f"Cal {s}", "cam0", "cam1"):   # cam0 = left here
            pairs.append((f"S{s}_{idx}", lp, rp))
    import pickle
    store = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    todo = [p for p in pairs if p[0] not in store]
    if todo:
        log(f"finding checkerboard corners in {len(todo)} calibration pairs")
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(lambda p: (_corners(p[1]), _corners(p[2])), todo))
        for (k, _, _), (cl, cr) in zip(todo, res):
            store[k] = (cl, cr)
        cache.write_bytes(pickle.dumps(store))
    size = imread(pairs[0][1]).shape[1::-1]
    obj = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2) * SQUARE_MM
    rs = lambda c: None if c is None else c.reshape(-1, 1, 2).astype(np.float32)
    L = [(k, rs(store[k][0]), rs(store[k][1])) for k, _, _ in pairs]
    flags = 0
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-9)
    mono = {}
    for side in (0, 1):
        views = [v[1 + side] for v in L if v[1 + side] is not None]
        rms, K, D, _, _ = cv2.calibrateCamera([obj] * len(views), views, size, None, None, flags=flags, criteria=crit)
        mono[side] = (K, D, rms)
    both = [v for v in L if v[1] is not None and v[2] is not None]
    keep = list(range(len(both)))
    KL, DL, KR, DR = mono[0][0], mono[0][1], mono[1][0], mono[1][1]
    for it in range(6):
        sel = [both[i] for i in keep]
        rms, KL, DL, KR, DR, R, T, E, F, _, _, per = cv2.stereoCalibrateExtended(
            [obj] * len(sel), [v[1] for v in sel], [v[2] for v in sel], KL, DL, KR, DR, size, np.eye(3), np.zeros((3, 1)),
            flags=cv2.CALIB_USE_INTRINSIC_GUESS, criteria=crit)
        e = per.max(1)
        thr = max(3 * np.median(e), 0.75)
        bad = e > thr
        if not bad.any():
            break
        keep = [i for i, b in zip(keep, bad) if not b]
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(KL, DL, KR, DR, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    C = dict(KL=KL, DL=DL, KR=KR, DR=DR, R=R, T=T, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, size=np.array(size),
             rms=rms, n_pairs=len(keep), n_detected=len(both))
    # sanity: triangulated square size on the kept views
    sq = []
    for v in [both[i] for i in keep][:40]:
        ul = cv2.undistortPoints(v[1], KL, DL, R=R1, P=P1).reshape(-1, 2)
        ur = cv2.undistortPoints(v[2], KR, DR, R=R2, P=P2).reshape(-1, 2)
        X = cv2.triangulatePoints(P1, P2, ul.T, ur.T)
        X = (X[:3] / X[3]).T.reshape(BOARD[1], BOARD[0], 3)
        sq += list(np.linalg.norm(np.diff(X, axis=1), axis=2).ravel()) + list(np.linalg.norm(np.diff(X, axis=0), axis=2).ravel())
    C["square_mm"] = np.array([np.mean(sq), np.std(sq)])
    np.savez(calib_file, **C)
    log(f"calibration: {len(keep)}/{len(both)} pairs kept, stereo RMS {rms:.3f} px, baseline "
        f"{np.linalg.norm(T):.2f} mm, triangulated square {np.mean(sq):.3f} +- {np.std(sq):.3f} mm (true {SQUARE_MM})")
    return C


# ============================================================================ 2. frames + SIFT stereo
class Rig:
    def __init__(self, C):
        size = tuple(int(x) for x in C["size"])
        self.maps = [cv2.initUndistortRectifyMap(C["KL"], C["DL"], C["R1"], C["P1"], size, cv2.CV_32FC1),
                     cv2.initUndistortRectifyMap(C["KR"], C["DR"], C["R2"], C["P2"], size, cv2.CV_32FC1)]
        P1, P2 = C["P1"], C["P2"]
        self.f, self.cx, self.cy = P1[0, 0], P1[0, 2], P1[1, 2]
        self.B = -P2[0, 3] / P2[0, 0]                      # baseline (mm), right camera at +x
        self.K = P1[:3, :3].copy()

    def rectify(self, img, side):
        return cv2.remap(img, *self.maps[side], cv2.INTER_LINEAR)

    def xyz(self, u, v, d):
        Z = self.f * self.B / d
        return np.stack([(u - self.cx) * Z / self.f, (v - self.cy) * Z / self.f, Z], -1)


def sift_stereo(sift, gl, gr, rig, dmin=20.0, dmax=700.0, max_kp=20000):
    """All left SIFT keypoints (strongest max_kp) with their right-image match where one exists
    (uR = nan otherwise). Matches are searched along the same rectified row only."""
    kl, dl = sift.detectAndCompute(gl, None)
    kr, dr = sift.detectAndCompute(gr, None)
    if dl is None or dr is None:
        return None
    pl = np.array([k.pt for k in kl], np.float32)
    pr = np.array([k.pt for k in kr], np.float32)
    order = np.argsort(pr[:, 1])
    pr_s, dr_s = pr[order], dr[order]
    vr = pr_s[:, 1]
    best = np.full(len(pl), -1)
    for i0 in range(0, len(pl), 512):                    # chunked, row-constrained matching
        sl = slice(i0, min(i0 + 512, len(pl)))
        P, Dd = pl[sl], dl[sl]
        lo = np.searchsorted(vr, P[:, 1].min() - 1.5)
        hi = np.searchsorted(vr, P[:, 1].max() + 1.5)
        if hi <= lo:
            continue
        Q, DQ = pr_s[lo:hi], dr_s[lo:hi]
        dist = np.sqrt(np.maximum((Dd ** 2).sum(1)[:, None] + (DQ ** 2).sum(1)[None] - 2 * Dd @ DQ.T, 0))
        disp = P[:, None, 0] - Q[None, :, 0]
        ok = (np.abs(P[:, None, 1] - Q[None, :, 1]) <= 1.5) & (disp > dmin) & (disp < dmax)
        dist[~ok] = np.inf
        j = np.argsort(dist, 1)[:, :2]
        d1 = np.take_along_axis(dist, j[:, :1], 1)[:, 0]
        d2 = np.take_along_axis(dist, j[:, 1:2], 1)[:, 0] if dist.shape[1] > 1 else np.full(len(d1), np.inf)
        good = np.isfinite(d1) & (d1 < 0.8 * d2)
        best[sl][good] = order[lo + j[good, 0]]
    m = best >= 0
    # one right keypoint may be claimed twice: keep the smaller descriptor distance only
    idx_l = np.flatnonzero(m)
    idx_r = best[m]
    dd = np.linalg.norm(dl[idx_l] - dr[idx_r], axis=1)
    o = np.lexsort((dd, idx_r))
    first = np.r_[True, idx_r[o][1:] != idx_r[o][:-1]]
    idx_l, idx_r, dd = idx_l[o][first], idx_r[o][first], dd[o][first]
    uR = np.full(len(pl), np.nan)
    uR[idx_l] = pr[idx_r, 0]
    resp = np.array([k.response for k in kl])
    keep = np.argsort(-(resp + 1e3 * np.isfinite(uR)))[:max_kp]       # stereo keypoints first
    d = dl[keep].astype(np.float32)                                     # RootSIFT for frame matching
    d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-9)).astype(np.float32)
    return dict(uL=pl[keep, 0].astype(np.float64), vL=pl[keep, 1].astype(np.float64), uR=uR[keep],
                desc=d, n_left=len(kl), n_stereo=int(np.isfinite(uR).sum()))


def refine_rig(C, pairs, sift, n_frames=30):
    """The rig may sit slightly differently on the data than on the checkerboard day. Re-estimate the
    right camera's rotation from SIFT matches between the raw left/right images of the dataset so that
    rectified rows line up again. Baseline length is kept from the checkerboard. The epipolar (Sampson) error
    is minimised, which constrains all three angles including the yaw that sets the disparity offset."""
    sel = pairs[:: max(1, len(pairs) // n_frames)]
    PL, PR = [], []
    bf = cv2.BFMatcher(cv2.NORM_L2)
    for idx, lp, rp in sel:
        gl, gr = imread(lp, cv2.IMREAD_GRAYSCALE), imread(rp, cv2.IMREAD_GRAYSCALE)
        kl, dl = sift.detectAndCompute(gl, None)
        kr, dr = sift.detectAndCompute(gr, None)
        if dl is None or dr is None or len(kl) < 50 or len(kr) < 50:
            continue
        mm = [m[0] for m in bf.knnMatch(dl, dr, k=2) if len(m) == 2 and m[0].distance < 0.7 * m[1].distance]
        if len(mm) < 30:
            continue
        a = np.float32([kl[m.queryIdx].pt for m in mm])
        b = np.float32([kr[m.trainIdx].pt for m in mm])
        Fm, inl = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 1.0, 0.999)
        if inl is None:
            continue
        inl = inl.ravel() > 0
        PL.append(a[inl]); PR.append(b[inl])
    PL, PR = np.vstack(PL).reshape(-1, 1, 2), np.vstack(PR).reshape(-1, 1, 2)
    size = tuple(int(x) for x in C["size"])

    def rect(w):
        Rc = cv2.Rodrigues(np.asarray(w, float))[0]
        R, T = Rc @ C["R"], Rc @ C["T"].reshape(3, 1)
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(C["KL"], C["DL"], C["KR"], C["DR"], size, R, T,
                                                    flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        return R, T, R1, R2, P1, P2, Q

    def dy(w):
        _, _, R1, R2, P1, P2, _ = rect(w)
        ul = cv2.undistortPoints(PL, C["KL"], C["DL"], R=R1, P=P1).reshape(-1, 2)
        ur = cv2.undistortPoints(PR, C["KR"], C["DR"], R=R2, P=P2).reshape(-1, 2)
        return ul[:, 1] - ur[:, 1], ul[:, 0] - ur[:, 0]

    # Sampson (epipolar) error in normalised coordinates: unlike the rectified row error it also sees the
    # yaw (rotation about the vertical axis), which acts as a disparity offset and so sets the depth scale
    xl = cv2.undistortPoints(PL, C["KL"], C["DL"]).reshape(-1, 2)
    xr = cv2.undistortPoints(PR, C["KR"], C["DR"]).reshape(-1, 2)
    hl, hr = np.c_[xl, np.ones(len(xl))], np.c_[xr, np.ones(len(xr))]
    fpx = C["KL"][0, 0]

    def sampson(w):
        Rc = cv2.Rodrigues(np.asarray(w, float))[0]
        R, T = Rc @ C["R"], (Rc @ C["T"].reshape(3, 1)).ravel()
        E = np.array([[0, -T[2], T[1]], [T[2], 0, -T[0]], [-T[1], T[0], 0]]) @ R
        Ex, Etx = hl @ E.T, hr @ E
        return fpx * np.sum(hr * Ex, 1) / np.sqrt(Ex[:, 0] ** 2 + Ex[:, 1] ** 2 + Etx[:, 0] ** 2 + Etx[:, 1] ** 2)

    d0, _ = dy([0, 0, 0])
    res = least_squares(sampson, np.zeros(3), loss="soft_l1", f_scale=0.5, diff_step=1e-7, x_scale=1e-3)
    w = res.x
    d1, _ = dy(w)
    R, T, R1, R2, P1, P2, Q = rect(w)
    C = dict(C)
    C.update(R=R, T=T, R1=R1, R2=R2, P1=P1, P2=P2, Q=Q)
    info = dict(matches=int(len(PL)), frames=len(sel), rotation_deg=np.degrees(w).round(4).tolist(),
                dy_median_before_px=float(np.median(d0)), dy_median_after_px=float(np.median(d1)),
                dy_mad_after_px=float(np.median(np.abs(d1 - np.median(d1)))),
                sampson_median_px=float(np.median(np.abs(sampson(w)))))
    log(f"rig refined on the data: rotation {info['rotation_deg']} deg, rectified dy median "
        f"{info['dy_median_before_px']:+.2f} -> {info['dy_median_after_px']:+.2f} px ({len(PL)} matches)")
    return C, info


# ============================================================================ 3. frame matching
def match_descriptors(D, ratio=0.85):
    """Mutual nearest neighbours with ratio test for all frame pairs. Returns {(i,j): (ia, jb)}."""
    out = {}
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        T = [torch.from_numpy(d).to(dev) for d in D]
        for i in range(len(D)):
            for j in range(i + 1, len(D)):
                d = torch.cdist(T[i], T[j])
                v1, n1 = d.topk(2, dim=1, largest=False)
                v2, n2 = d.topk(2, dim=0, largest=False)
                a = torch.arange(len(T[i]), device=dev)
                mutual = n2[0][n1[:, 0]] == a
                ok = mutual & (v1[:, 0] < ratio * v1[:, 1]) & (v2[0][n1[:, 0]] < ratio * v2[1][n1[:, 0]])
                ia = a[ok].cpu().numpy()
                out[(i, j)] = (ia, n1[ok, 0].cpu().numpy())
    except ImportError:
        bf = cv2.BFMatcher(cv2.NORM_L2)
        for i in range(len(D)):
            for j in range(i + 1, len(D)):
                m1 = bf.knnMatch(D[i], D[j], k=2)
                m2 = bf.knnMatch(D[j], D[i], k=2)
                back = {m[0].queryIdx: m[0].trainIdx for m in m2 if len(m) == 2 and m[0].distance < ratio * m[1].distance}
                pairs = [(m[0].queryIdx, m[0].trainIdx) for m in m1
                         if len(m) == 2 and m[0].distance < ratio * m[1].distance and back.get(m[0].trainIdx) == m[0].queryIdx]
                out[(i, j)] = (np.array([p[0] for p in pairs], int), np.array([p[1] for p in pairs], int))
    return out


def _pnp(X, uv, K):
    if len(X) < 8:
        return None
    ok, rv, tv, inl = cv2.solvePnPRansac(X, uv, K, None, iterationsCount=3000, reprojectionError=2.0,
                                         confidence=0.9999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 8:
        return None
    inl = inl.ravel()
    rv, tv = cv2.solvePnPRefineLM(X[inl], uv[inl], K, None, rv, tv)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(rv)[0], tv.ravel()
    return T, len(inl)


def verify_link(Fi, Fj, ia, jb, K, B, min_inl):
    """PnP-RANSAC both ways (3D from the frame that has stereo, 2D in the other); the better pose is
    checked on every match: reprojection < 2 px into whichever frame is 2D, and where both frames have
    stereo, their 3D points must agree within the stereo noise. Returns (T_ji = j_from_i, inlier mask)."""
    si, sj = np.isfinite(Fi["uR"][ia]), np.isfinite(Fj["uR"][jb])
    cand = []
    r = _pnp(Fi["X"][ia][si], np.c_[Fj["uL"][jb], Fj["vL"][jb]][si], K)
    if r:
        cand.append((r[1], r[0]))
    r = _pnp(Fj["X"][jb][sj], np.c_[Fi["uL"][ia], Fi["vL"][ia]][sj], K)
    if r:
        cand.append((r[1], np.linalg.inv(r[0])))
    if not cand:
        return None
    T = max(cand, key=lambda c: c[0])[1]                    # j_from_i
    Ti = np.linalg.inv(T)

    def proj(X):
        return X[:, :2] / np.maximum(X[:, 2:3], 1e-6) * K[0, 0] + K[:2, 2]
    m = np.zeros(len(ia), bool)
    uvi, uvj = np.c_[Fi["uL"][ia], Fi["vL"][ia]], np.c_[Fj["uL"][jb], Fj["vL"][jb]]
    Xi_j = Fi["X"][ia] @ T[:3, :3].T + T[:3, 3]             # i's 3D in j
    Xj_i = Fj["X"][jb] @ Ti[:3, :3].T + Ti[:3, 3]
    ri = np.where(si, np.linalg.norm(proj(Xi_j) - uvj, axis=1), np.inf)
    rj = np.where(sj, np.linalg.norm(proj(Xj_i) - uvi, axis=1), np.inf)
    m = (np.minimum(ri, rj) < 2.0)
    both = si & sj
    z = np.maximum(Xi_j[:, 2], Fj["X"][jb][:, 2])
    tol = 3.0 + 4 * 0.3 * z ** 2 / (K[0, 0] * B)
    m[both] &= np.linalg.norm(Xi_j[both] - Fj["X"][jb][both], axis=1) < tol[both]
    if m.sum() < min_inl:
        return None
    return T, m


# ============================================================================ 5. stereo bundle adjustment
def rodrigues_batch(r):
    th = np.linalg.norm(r, axis=1, keepdims=True)
    k = r / np.maximum(th, 1e-12)
    K = np.zeros((len(r), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    s, c = np.sin(th)[:, :, None], np.cos(th)[:, :, None]
    return np.eye(3)[None] + s * K + (1 - c) * K @ K


def bundle_adjust(poses, X, obs, rig, fixed, delta0=0.0, f_scale=1.0, iters=60, fix_delta=False):
    """poses: (F,6) cam_from_world [rvec, t]; X: (P,3) world; obs: (N,) records cam, pt, uL, vL, uR.
    Optimises free poses, all points and the global disparity offset delta."""
    F, P = len(poses), len(X)
    free = np.array([i for i in range(F) if i != fixed])
    fi = {c: k for k, c in enumerate(free)}
    nc = len(free) * 6
    cam, pt = obs["cam"], obs["pt"]
    meas = np.stack([obs["uL"], obs["vL"], obs["uR"]], 1)
    hasR = np.isfinite(meas[:, 2])
    meas[~hasR, 2] = 0.0
    f, cx, cy, B = rig.f, rig.cx, rig.cy, rig.B

    def unpack(x):
        Pp = poses.copy()
        Pp[free] = x[:nc].reshape(-1, 6)
        return Pp, x[nc:nc + 3 * P].reshape(-1, 3), (delta0 if fix_delta else x[-1])

    def resid(x):
        Pp, Xw, d = unpack(x)
        Rm = rodrigues_batch(Pp[:, :3])
        Xc = np.einsum("nij,nj->ni", Rm[cam], Xw[pt]) + Pp[cam, 3:]
        z = np.maximum(Xc[:, 2], 1.0)
        uL = f * Xc[:, 0] / z + cx
        vL = f * Xc[:, 1] / z + cy
        uR = f * (Xc[:, 0] - B) / z + cx + d
        r = np.stack([uL, vL, uR], 1) - meas
        r[:, 2] = np.where(hasR, r[:, 2], 0.0)
        return r.ravel()

    n = len(cam)
    from scipy.sparse import coo_matrix
    rows, cols = [], []
    has = cam != fixed
    cc = np.array([fi.get(c, 0) for c in cam])
    obs_i = np.arange(n)
    for k in range(3):
        r = 3 * obs_i + k
        for j in range(6):
            rows.append(r[has]); cols.append(cc[has] * 6 + j)
        for j in range(3):
            rows.append(r); cols.append(nc + 3 * pt + j)
    if not fix_delta:
        rows.append(3 * obs_i[hasR] + 2); cols.append(np.full(int(hasR.sum()), nc + 3 * P))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    A = coo_matrix((np.ones(len(rows), np.uint8), (rows, cols)), shape=(3 * n, nc + 3 * P + (0 if fix_delta else 1)))
    x0 = np.r_[poses[free].ravel(), X.ravel()] if fix_delta else np.r_[poses[free].ravel(), X.ravel(), delta0]
    res = least_squares(resid, x0, jac_sparsity=A.tocsr(), loss="huber", f_scale=f_scale, x_scale="jac",
                        method="trf", tr_solver="lsmr", max_nfev=iters, xtol=1e-15, ftol=1e-10, gtol=1e-10,
                        verbose=0)
    Pp, Xw, d = unpack(res.x)
    r = res.fun.reshape(-1, 3)
    bundle_adjust.cost = float(res.cost)
    return Pp, Xw, d, np.linalg.norm(r, axis=1)


# ============================================================================ 6. dense
def sgbm_points(gl, gr, cl, rig, frame, delta, max_depth):
    """Dense disparity at half resolution (SGBM, full 8-path mode, left-right checked), in full-res
    pixel units. Returns points (left rectified camera frame), colours and the share of the frame's
    SIFT stereo matches that the dense disparity reproduces within 1 px (a quality check)."""
    st = np.isfinite(frame["uR"])
    ds = (frame["uL"] - frame["uR"])[st]
    dlo = max(np.percentile(ds, 1), rig.f * rig.B / max_depth)
    mind = int(max(0, np.floor((dlo / 2 - 8) / 16) * 16))
    num = int(np.clip(np.ceil((np.percentile(ds, 99.5) / 2 + 8 - mind) / 16) * 16, 32, 400))
    a, b = cv2.pyrDown(gl), cv2.pyrDown(gr)
    bs = 5
    sg = cv2.StereoSGBM_create(minDisparity=mind, numDisparities=num, blockSize=bs, P1=8 * bs * bs, P2=32 * bs * bs,
                               disp12MaxDiff=1, uniquenessRatio=5, speckleWindowSize=100, speckleRange=1,
                               preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_HH)
    d2 = sg.compute(a, b).astype(np.float32) / 16.0
    valid = d2 > mind
    uS, vS = (frame["uL"][st] / 2).astype(int), (frame["vL"][st] / 2).astype(int)
    dd = d2[vS, uS]
    okS = dd > mind
    agree = float(np.mean(np.abs(2 * dd[okS] - ds[okS]) < 1.0)) if okS.sum() > 20 else 0.0
    v, u = np.nonzero(valid)
    d = 2 * d2[v, u] + delta
    uf, vf = 2 * u + 0.5, 2 * v + 0.5                     # half-res pixel centre in full-res pixels
    ok = d > 1
    P = rig.xyz(uf[ok], vf[ok], d[ok])
    keep = P[:, 2] < max_depth
    col = cl[np.minimum(2 * v[ok][keep], cl.shape[0] - 1), np.minimum(2 * u[ok][keep], cl.shape[1] - 1)][:, ::-1]
    pix = (v[ok][keep] * a.shape[1] + u[ok][keep]).astype(np.int32)       # half-res pixel index
    return P[keep], col, agree, pix, a.shape


def tsdf_surface(depth_maps, poses, rig, lo, hi, vox, trunc, min_obs=2):
    """Truncated signed distance fusion (GPU) of the per-frame depth maps over the box lo..hi (output
    frame): each voxel holds the depth-weighted mean signed distance to the observed surfaces along the
    camera rays, so the noise of single depth maps averages out. Returns the zero-crossing surface
    points (linear interpolation between voxels), colours and normals (TSDF gradient, pointing out)."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dims = np.ceil((hi - lo) / vox).astype(int) + 1
    nvox = int(np.prod(dims))
    T = torch.zeros(nvox, device=dev)
    Wt = torch.zeros(nvox, device=dev)
    Nobs = torch.zeros(nvox, device=dev, dtype=torch.int16)
    Col = torch.zeros(nvox, 3, device=dev)
    Wc = torch.zeros(nvox, device=dev)
    f2, cx2, cy2 = rig.f / 2, (rig.cx - 0.5) / 2, (rig.cy - 0.5) / 2
    chunk = 8_000_000
    lo_t = torch.tensor(lo, device=dev, dtype=torch.float32)
    for c, dimg, cimg in depth_maps:
        Tc = np.linalg.inv(poses[c])
        R = torch.tensor(Tc[:3, :3], device=dev, dtype=torch.float32)
        t = torch.tensor(Tc[:3, 3], device=dev, dtype=torch.float32)
        D = torch.tensor(dimg, device=dev)
        Ci = torch.tensor(cimg[:, :, ::-1].copy(), device=dev, dtype=torch.float32) / 255.0
        hh, ww = dimg.shape
        for s0 in range(0, nvox, chunk):
            ids = torch.arange(s0, min(s0 + chunk, nvox), device=dev)
            iz = ids % dims[2]
            iy = (ids // dims[2]) % dims[1]
            ix = ids // (dims[1] * dims[2])
            Xw = torch.stack([ix, iy, iz], 1).float() * vox + lo_t
            Xc = Xw @ R.T + t
            z = Xc[:, 2]
            u = torch.round(f2 * Xc[:, 0] / z.clamp(min=1) + cx2).long()
            v = torch.round(f2 * Xc[:, 1] / z.clamp(min=1) + cy2).long()
            inim = (z > 100) & (u >= 0) & (u < ww) & (v >= 0) & (v < hh)
            idx = torch.nonzero(inim).squeeze(1)
            if len(idx) == 0:
                continue
            d = D[v[idx], u[idx]]
            sdf = d - z[idx]
            ok = (d > 0) & (sdf > -trunc)
            idx, d, sdf = idx[ok], d[ok], sdf[ok]
            g = ids[idx]
            w = (1000.0 / d) ** 2                                   # near (more precise) depth counts more
            tv = (sdf / trunc).clamp(max=1.0)
            T[g] = (T[g] * Wt[g] + tv * w) / (Wt[g] + w)
            Wt[g] += w
            near = sdf.abs() < trunc
            Nobs[g[near]] += 1
            gc = g[near]
            cc = Ci[v[idx][near], u[idx][near]]
            Col[gc] = (Col[gc] * Wc[gc, None] + cc) / (Wc[gc, None] + 1)
            Wc[gc] += 1
    T3, N3 = T.reshape(*dims), Nobs.reshape(*dims)
    obs = (N3 >= min_obs)
    pts, cols, nrms = [], [], []
    C3 = Col.reshape(*dims, 3)
    gx, gy, gz = torch.gradient(T3)
    for ax in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[ax], sl1[ax] = slice(0, -1), slice(1, None)
        ta, tb = T3[tuple(sl0)], T3[tuple(sl1)]
        m = (ta * tb < 0) & obs[tuple(sl0)] & obs[tuple(sl1)] & (ta.abs() < 0.99) & (tb.abs() < 0.99)
        ii = torch.nonzero(m)
        fr = (ta[m] / (ta[m] - tb[m])).unsqueeze(1)
        P = ii.float()
        P[:, ax] += fr[:, 0]
        pts.append(P * vox + lo_t)
        i0 = tuple(ii.T)
        i1 = list(ii.T.clone())
        i1[ax] = i1[ax] + 1
        i1 = tuple(i1)
        cols.append(C3[i0] * (1 - fr) + C3[i1] * fr)
        gr = torch.stack([gx[i0], gy[i0], gz[i0]], 1) * (1 - fr) + torch.stack([gx[i1], gy[i1], gz[i1]], 1) * fr
        nrms.append(gr / gr.norm(dim=1, keepdim=True).clamp(min=1e-9))
    P = torch.cat(pts).cpu().numpy().astype(np.float64)
    Cc = torch.cat(cols).clamp(0, 1).cpu().numpy().astype(np.float64)
    Nn = torch.cat(nrms).cpu().numpy().astype(np.float64)
    info = dict(voxel_mm=vox, trunc_mm=trunc, grid=dims.tolist(), frames=len(depth_maps), surface_points=len(P))
    del T, Wt, Nobs, Col, Wc
    return P, Cc, Nn, info


# ============================================================================ 9. measurements
def period_fit(z, y, lo=60.0, hi=150.0):
    """Best period (mm) of signal y(z) by least-squares sinusoid fit over a fine grid (2 mm bins first)."""
    bins = np.arange(z.min(), z.max() + 2.0, 2.0)
    k = np.digitize(z, bins)
    cnt = np.bincount(k, minlength=len(bins) + 1)
    ys = np.bincount(k, y, minlength=len(bins) + 1)
    ok = cnt > 3
    z, y = (np.r_[bins[0] - 1.0, bins + 1.0])[ok], ys[ok] / cnt[ok]
    y = y - np.polyval(np.polyfit(z, y, 2), z)
    best = (0, None)
    for p in np.arange(lo, hi, 0.05):
        w = 2 * np.pi / p
        A = np.c_[np.sin(w * z), np.cos(w * z)]
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        amp = np.hypot(*c)
        if amp > best[0]:
            best = (amp, p)
    resid = np.std(y)
    return best[1], best[0] / max(resid, 1e-9)


def robust_extent(xy, ang_deg, q=0.3, centre=False):
    """Side lengths of the rectangle at angle ang_deg that holds all but q % of the points per side."""
    a = np.radians(ang_deg)
    ex, ey = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    u, v = xy @ ex, xy @ ey
    (u0, u1), (v0, v1) = np.percentile(u, [q, 100 - q]), np.percentile(v, [q, 100 - q])
    if centre:
        return float(u1 - u0), float(v1 - v0), ex * (u0 + u1) / 2 + ey * (v0 + v1) / 2
    return float(u1 - u0), float(v1 - v0)


def wall_segments(pts, top, min_pts=800):
    """Vertical wall faces in the wall band: RANSAC planes, each split into contiguous runs along the wall.
    Returns runs with their corner-to-corner length (robust end percentiles), normal and support."""
    z = pts[:, 2]
    W = pts[(z > 80) & (z < 0.6 * top)]
    rest = np.ones(len(W), bool)
    segs = []
    for _ in range(14):
        if rest.sum() < min_pts:
            break
        idx = np.where(rest)[0]
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(W[idx]))
        pl, inl = pc.segment_plane(8.0, 3, 3000)
        n = np.array(pl[:3]) / np.linalg.norm(pl[:3])
        near = rest & (np.abs(W @ n + pl[3] / np.linalg.norm(pl[:3])) < 15)
        if len(inl) < min_pts:
            break
        rest &= ~near
        if abs(n[2]) > 0.15:
            continue
        t = np.array([-n[1], n[0], 0.0]) / np.hypot(n[0], n[1])
        s_ = np.sort(W[near] @ t)
        cut = np.where(np.diff(s_) > 40)[0]
        for a_, b_ in zip(np.r_[0, cut + 1], np.r_[cut + 1, len(s_)]):
            run = s_[a_:b_]
            if len(run) < min_pts:
                continue
            lo, hi = np.percentile(run, [0.5, 99.5])
            if hi - lo < 150:
                continue
            n2 = n[:2] / np.hypot(n[0], n[1])
            off = float(-pl[3] / np.linalg.norm(pl[:3]))
            base = n2 * off / np.hypot(n[0], n[1])
            segs.append(dict(length_mm=float(hi - lo), normal=np.round(n2, 4).tolist(), n=int(len(run)),
                             offset_mm=off, s=(float(lo), float(hi)),
                             p0=(base + t[:2] * lo).tolist(), p1=(base + t[:2] * hi).tolist()))
    # a ghost (second, slightly offset copy of the same wall) is parallel, close and overlapping: keep the bigger
    segs.sort(key=lambda q: -q["n"])
    keep = []
    for q in segs:
        dup = False
        for k in keep:
            same_dir = abs(np.dot(q["normal"], k["normal"])) > 0.985
            if same_dir and abs(abs(q["offset_mm"]) - abs(k["offset_mm"])) < 60:
                sgn = np.sign(np.dot(q["normal"], k["normal"]))
                a0, a1 = sorted([sgn * q["s"][0], sgn * q["s"][1]])
                ov = min(a1, k["s"][1]) - max(a0, k["s"][0])
                if ov > 0.5 * min(q["length_mm"], k["length_mm"]):
                    dup = True
                    break
        if not dup:
            keep.append(q)
    keep.sort(key=lambda q: -q["length_mm"])
    for q in keep:
        q.pop("s")
    return keep


def rectilinear_walls(segs, tol_deg=10.0):
    """Walls of a right-angled footprint: each wall is u = c (or v = c) with an extent; each end is snapped to
    the perpendicular wall it meets, so the length is outside corner to outside corner even where the
    reconstruction thins out near a corner. Returns lengths (mm) with their line and extent in the wall frame."""
    if not segs:
        return []
    d0 = np.array(segs[0]["p1"]) - np.array(segs[0]["p0"])
    u = d0 / np.linalg.norm(d0)
    v = np.array([-u[1], u[0]])
    walls = []
    ct = np.cos(np.radians(tol_deg))
    for q in segs:
        p0, p1 = np.array(q["p0"]), np.array(q["p1"])
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        if abs(d @ u) > ct:
            walls.append(dict(axis=0, c=float((p0 + p1) @ v / 2), a=float(min(p0 @ u, p1 @ u)),
                              b=float(max(p0 @ u, p1 @ u)), n=q["n"]))
        elif abs(d @ v) > ct:
            walls.append(dict(axis=1, c=float((p0 + p1) @ u / 2), a=float(min(p0 @ v, p1 @ v)),
                              b=float(max(p0 @ v, p1 @ v)), n=q["n"]))
    # merge collinear pieces of one wall (gaps in the reconstruction)
    walls.sort(key=lambda w: -w["n"])
    merged = []
    for w in walls:
        for m in merged:
            if m["axis"] == w["axis"] and abs(m["c"] - w["c"]) < 40 and w["a"] < m["b"] + 150 and w["b"] > m["a"] - 150:
                m["a"], m["b"], m["n"] = min(m["a"], w["a"]), max(m["b"], w["b"]), m["n"] + w["n"]
                break
        else:
            merged.append(dict(w))
    out = []
    for w in merged:
        perp = [p for p in merged if p["axis"] != w["axis"] and p["a"] - 80 < w["c"] < p["b"] + 80]
        L = w["b"] - w["a"]
        a, b = w["a"], w["b"]
        lo = [p["c"] for p in perp if abs(p["c"] - w["a"]) < 0.3 * L + 60]
        hi = [p["c"] for p in perp if abs(p["c"] - w["b"]) < 0.3 * L + 60]
        if lo:
            a = min(lo, key=lambda c: abs(c - w["a"]))
        if hi:
            b = min(hi, key=lambda c: abs(c - w["b"]))
        out.append(dict(length_mm=float(b - a), raw_mm=float(L), snapped=[bool(lo), bool(hi)], axis=w["axis"],
                        line_mm=round(w["c"], 1), n=w["n"]))
    out.sort(key=lambda w: -w["length_mm"])
    return out


def measure(obj_pts, obj_nrm, obj_col, truth):
    res = {}
    z = obj_pts[:, 2]
    top = float(np.percentile(z, 99.95))
    res["ground_to_roof_top_in"] = top / IN
    # walls: the footprint's axes follow the biggest vertical wall plane; overall length and width are the
    # robust extents (0.5 / 99.5 %) of the wall band along those axes, i.e. outside face to outside face
    segs = wall_segments(obj_pts, top)
    if segs:
        big = max(segs, key=lambda q: q["n"])
        nA = np.array(big["normal"]); nB = np.array([-nA[1], nA[0]])
        band = (z > 100) & (z < 0.6 * top)
        ext = []
        for ax in (nA, nB):
            pr = obj_pts[band, :2] @ ax
            lo_, hi_ = np.percentile(pr, [0.5, 99.5])
            ext.append(float(hi_ - lo_))
        res["footprint_in"] = sorted([e / IN for e in ext])
        res["wall_faces_in"] = [round(w["length_mm"] / IN, 2) for w in rectilinear_walls(segs)]
    # siding: RANSAC the vertical wall planes in the wall band; along each wall the lap shadows give a
    # periodic brightness (and depth) profile vs height whose period is the course height
    band = (z > 80) & (z < 0.6 * top)
    W, Wc = obj_pts[band], np.asarray(obj_col, float)[band].mean(1)
    rest = np.ones(len(W), bool)
    per = []
    for _ in range(6):
        if rest.sum() < 5000 or len(per) >= 4:
            break
        idx = np.where(rest)[0]
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(W[idx]))
        pl, inl = pc.segment_plane(10.0, 3, 3000)
        n = np.array(pl[:3])
        near = rest & (np.abs(W @ n + pl[3]) < 20)
        rest &= ~near
        if abs(n[2]) > 0.2 or near.sum() < 5000:
            continue
        zz = W[near, 2]
        pb, sb = period_fit(zz, Wc[near])
        pd, sd = period_fit(zz, W[near] @ n + pl[3])
        per.append(dict(normal=np.round(n, 3).tolist(), n=int(near.sum()), brightness_period_mm=pb,
                        brightness_strength=sb, depth_period_mm=pd, depth_strength=sd))
    res["siding_walls"] = per
    good = [q["brightness_period_mm"] for q in per if q["brightness_strength"] > 0.5]
    res["siding_course_in"] = float(np.median(good)) / IN if good else None
    # roof: up-facing points in the top part, plane fit, extent in the plane
    up = (z > 0.7 * top) & (np.abs(obj_nrm[:, 2]) > 0.6)
    R = obj_pts[up]
    if len(R) > 500:
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(R))
        plane, inl = pc.segment_plane(8.0, 3, 2000)
        n = np.array(plane[:3]) / np.linalg.norm(plane[:3])
        n = n if n[2] > 0 else -n
        c0 = R[inl].mean(0)
        Rall = obj_pts[(np.abs((obj_pts - c0) @ n) < 40) & (z > 0.6 * top)]   # all panels (they overlap in steps)
        e_up = np.array([0, 0, 1.0]) - n * n[2]                             # up-slope direction in the plane
        e_up /= np.linalg.norm(e_up)
        e_side = np.cross(n, e_up)
        uv = np.c_[Rall @ e_side, Rall @ e_up].astype(np.float32)
        (_, _), (_, _), rang = cv2.minAreaRect(uv)
        rw, rh = robust_extent(uv, rang)
        res["roof_in"] = sorted([rw / IN, rh / IN])
        res["roof_slope_deg"] = float(np.degrees(np.arccos(n[2])))
        # heights of the high and low roof edges: the plane's height at the robust up-slope extremes
        sU = Rall @ e_up
        lo, hi = np.percentile(sU, [0.3, 99.7])
        zc = lambda sv: c0[2] + (sv - c0 @ e_up) * e_up[2]
        res["roof_high_edge_in"] = float(zc(hi)) / IN
        res["roof_low_edge_in"] = float(zc(lo)) / IN
    if truth:
        cmp = {"ground_to_roof_top": (res.get("roof_high_edge_in", res["ground_to_roof_top_in"]), truth["ground_to_roof_top"])}
        if "roof_low_edge_in" in res:
            cmp["ground_to_roof_low_edge"] = (res["roof_low_edge_in"], truth["ground_to_roof_low_edge"])
            cmp["roof_long"] = (res["roof_in"][1], truth["roof_long"])
        if res.get("siding_course_in"):
            cmp["siding_course"] = (res["siding_course_in"], truth["siding_course"])
        if "footprint_in" in res:
            cmp["footprint_long"] = (res["footprint_in"][1], truth["footprint"][0])
            cmp["footprint_short"] = (res["footprint_in"][0], truth["footprint"][1])
        res["vs_tape"] = {k: dict(measured_in=round(m_, 3), tape_in=t, error_in=round(m_ - t, 3),
                                  error_pct=round(100 * (m_ / t - 1), 2)) for k, (m_, t) in cmp.items()}
    return res


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="model")
    ap.add_argument("--out", default=None)
    ap.add_argument("--min-inliers", type=int, default=20)
    ap.add_argument("--max-depth", type=float, default=3000.0, help="dense points beyond this (mm) are dropped")
    ap.add_argument("--voxel", type=float, default=3.0, help="fused cloud voxel (mm)")
    ap.add_argument("--support-mm", type=float, default=6.0)
    ap.add_argument("--fusion", default="tsdf", choices=["tsdf", "points"])
    ap.add_argument("--tsdf-voxel", type=float, default=4.0, help="TSDF voxel (mm)")
    ap.add_argument("--sdf-trunc", type=float, default=15.0, help="TSDF truncation distance (mm)")
    ap.add_argument("--min-views", type=int, default=2)
    ap.add_argument("--target-tris", type=int, default=1_500_000)
    ap.add_argument("--no-delta", action="store_true", help="do not estimate the disparity offset")
    ap.add_argument("--calib-npz", default=None, help="use this rig calibration (KL, DL, KR, DR, R, T) as is; skip the rig refinement")
    ap.add_argument("--reuse", action="store_true", help="reuse cached SIFT features and frame links")
    ap.add_argument("--min-agree", type=float, default=0.25,
                    help="skip a frame's dense points if fewer of its SIFT disparities are reproduced within 1 px")
    a = ap.parse_args()
    o3d.utility.random.seed(0)                                   # reproducible RANSAC (ground, roof, walls)
    np.random.seed(0)
    cv2.setRNGSeed(0)
    out = Path(a.out) if a.out else ROOT / "outputs" / "11_sift_pipeline" / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    rep = {"dataset": a.dataset}

    # 1 ---------------------------------------------------------------- calibration
    C = calibrate(out)
    rig = Rig(C)
    rep["calibration"] = dict(stereo_rms_px=float(C["rms"]), pairs=int(C["n_pairs"]), baseline_mm=float(rig.B),
                              rect_focal_px=float(rig.f), square_check_mm=C["square_mm"].tolist())

    # 2 ---------------------------------------------------------------- rig on the data, frames + SIFT stereo
    pairs = list_pairs(ROOT / "Data" / a.dataset, "cam1", "cam0")          # Data: cam1 = left
    sift = cv2.SIFT_create(nfeatures=25000, contrastThreshold=0.01)
    import pickle
    fcache = out / "cache_features.pkl"
    cached = pickle.loads(fcache.read_bytes()) if (a.reuse and fcache.exists()) else None
    if cached:
        C, rig_info, frames = cached["C"], cached["rig_info"], cached["frames"]
        log("features reused from cache")
    elif a.calib_npz:
        E = np.load(a.calib_npz, allow_pickle=True)
        C = dict(C)
        C.update({k: E[k] for k in ("KL", "DL", "KR", "DR", "R", "T")})
        size = tuple(int(x) for x in C["size"])
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(C["KL"], C["DL"], C["KR"], C["DR"], size, C["R"], C["T"],
                                                    flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
        C.update(R1=R1, R2=R2, P1=P1, P2=P2, Q=Q)
        rig_info = dict(external=str(a.calib_npz))
        frames = []
    else:
        C, rig_info = refine_rig(C, pairs, sift)
        frames = []
    rig = Rig(C)
    rep["rig_on_data"] = rig_info
    for idx, lp, rp in ([] if cached else pairs):
        cl, cr = imread(lp), imread(rp)
        rl, rr = rig.rectify(cl, 0), rig.rectify(cr, 1)
        gl, gr = cv2.cvtColor(rl, cv2.COLOR_BGR2GRAY), cv2.cvtColor(rr, cv2.COLOR_BGR2GRAY)
        s = sift_stereo(sift, gl, gr, rig)
        if s is None or s["n_stereo"] < 50:
            continue
        s.update(idx=idx, left=str(lp), right=str(rp))
        frames.append(s)
    if not cached:
        fcache.write_bytes(pickle.dumps(dict(C=C, rig_info=rig_info, frames=frames)))
    nkp = [f["n_stereo"] for f in frames]
    log(f"{len(frames)}/{len(pairs)} frames with SIFT stereo matches (median {int(np.median(nkp))} per frame)")
    rep["frames"] = dict(pairs=len(pairs), usable=len(frames), stereo_kp_median=int(np.median(nkp)))

    # 3 ---------------------------------------------------------------- links
    for f in frames:
        f["X"] = rig.xyz(f["uL"], f["vL"], np.nan_to_num(f["uL"] - f["uR"], nan=1.0))
    lcache = out / "cache_links.pkl"
    if a.reuse and lcache.exists() and cached:
        links, npairs = pickle.loads(lcache.read_bytes())
        log("frame links reused from cache")
    else:
        M = match_descriptors([f["desc"] for f in frames])
        npairs = len(M)
        links = {}
        for (i, j), (ia, jb) in M.items():
            if len(ia) < a.min_inliers:
                continue
            r = verify_link(frames[i], frames[j], ia, jb, rig.K, rig.B, a.min_inliers)
            if r is None:
                continue
            T, m = r
            links[(i, j)] = (T, ia[m], jb[m])
        lcache.write_bytes(pickle.dumps((links, npairs)))
    log(f"{len(links)} verified frame links (of {npairs} pairs)")

    # 4/5 -------------------------------------------------------------- poses, tracks, BA (with link pruning)
    import networkx as nx
    delta = 0.0
    removed = set()
    for rnd in range(4):
        G = nx.Graph()
        for (i, j), (T, ia, jb) in links.items():
            if (i, j) not in removed:
                G.add_edge(i, j, w=len(ia))
        comp = max(nx.connected_components(G), key=len)
        root = max(comp, key=lambda n: G.degree(n, weight="w"))
        Tw = {root: np.eye(4)}                                   # world_from_cam
        for u, v in nx.bfs_edges(nx.maximum_spanning_tree(G.subgraph(comp), weight="w"), root):
            T = links[(min(u, v), max(u, v))][0]                 # j_from_i
            T_vu = T if u < v else np.linalg.inv(T)              # v_from_u
            Tw[v] = Tw[u] @ np.linalg.inv(T_vu)
        if rnd > 0:                                              # keep the adjusted poses where we have them
            for n in Tw:
                if n in Tw_ba:
                    Tw[n] = Tw_ba[n]
        cams = sorted(comp)
        ci = {c: k for k, c in enumerate(cams)}
        # tracks (union-find over (frame, kp))
        parent = {}

        def find(x):
            while parent.get(x, x) != x:
                parent[x] = parent.get(parent[x], parent[x])
                x = parent[x]
            return x
        for (i, j), (T, ia, jb) in links.items():
            if (i, j) in removed or i not in ci or j not in ci:
                continue
            for p, q in zip(ia, jb):
                ra, rb = find((i, p)), find((j, q))
                if ra != rb:
                    parent[ra] = rb
        groups = {}
        for key in list(parent.keys()) + list(set(parent.values())):
            groups.setdefault(find(key), set()).add(key)
        tracks = [sorted(g) for g in groups.values() if len(g) >= 2 and len({k[0] for k in g}) == len(g)]
        tracks.sort(key=len, reverse=True)
        tracks = tracks[:60000]
        oc, op, ouL, ovL, ouR, Xinit = [], [], [], [], [], []
        kept = []
        for tr in tracks:
            ws = []
            for fr, kp in tr:
                F_ = frames[fr]
                if np.isfinite(F_["uR"][kp]):
                    Xc = rig.xyz(F_["uL"][kp], F_["vL"][kp], F_["uL"][kp] - F_["uR"][kp] + delta)
                    ws.append(Tw[fr][:3, :3] @ Xc + Tw[fr][:3, 3])
            if not ws:
                continue                                       # no stereo view: no metric start point
            t_i = len(kept)
            kept.append(tr)
            for fr, kp in tr:
                F_ = frames[fr]
                oc.append(ci[fr]); op.append(t_i)
                ouL.append(F_["uL"][kp]); ovL.append(F_["vL"][kp]); ouR.append(F_["uR"][kp])
            Xinit.append(np.median(ws, axis=0))
        tracks = kept
        obs = dict(cam=np.array(oc), pt=np.array(op), uL=np.array(ouL), vL=np.array(ovL), uR=np.array(ouR))
        poses = np.zeros((len(cams), 6))
        for c in cams:
            Tc = np.linalg.inv(Tw[c])
            poses[ci[c], :3] = cv2.Rodrigues(Tc[:3, :3])[0].ravel()
            poses[ci[c], 3:] = Tc[:3, 3]
        log(f"BA round {rnd}: {len(cams)} frames, {len(tracks)} tracks, {len(oc)} observations")
        Pp, Xw, d_new, err = bundle_adjust(poses, np.array(Xinit), obs, rig, ci[root], delta, iters=200)
        if not a.no_delta:
            delta = float(d_new)
        Tw_ba = {}
        for c in cams:
            Tc = np.eye(4)
            Tc[:3, :3] = cv2.Rodrigues(Pp[ci[c], :3])[0]
            Tc[:3, 3] = Pp[ci[c], 3:]
            Tw_ba[c] = np.linalg.inv(Tc)
        log(f"   reprojection error median {np.median(err):.2f} px, 90% {np.percentile(err, 90):.2f} px; "
            f"disparity offset {delta:+.4f} px (solver: {d_new:+.5f})")
        # prune links whose matches mostly fail after adjustment
        good_obs = {}
        for k in range(len(oc)):
            good_obs[(cams[oc[k]], op[k])] = err[k] < 3.0
        kp2track = {}
        for t_i, tr in enumerate(tracks):
            for fr, kp in tr:
                kp2track[(fr, kp)] = t_i
        newly = set()
        for (i, j), (T, ia, jb) in links.items():
            if (i, j) in removed or i not in ci or j not in ci:
                continue
            ok = [good_obs.get((i, kp2track.get((i, p), -1)), False) and good_obs.get((j, kp2track.get((j, q), -1)), False)
                  for p, q in zip(ia, jb)]
            if np.mean(ok) < 0.5:
                newly.add((i, j))
        log(f"   {len(newly)} links fail after adjustment: "
            f"{sorted((frames[i]['idx'], frames[j]['idx']) for i, j in newly)}")
        if not newly:
            break
        removed |= newly
    rep["sfm"] = dict(frames_posed=len(cams), links=len(links) - len(removed), links_removed=len(removed),
                      tracks=len(tracks), observations=len(oc), reproj_median_px=float(np.median(err)),
                      reproj_p90_px=float(np.percentile(err, 90)), disparity_offset_px=delta)

    # 6 ---------------------------------------------------------------- dense fusion
    allP, allC, allV, allF, skipped = [], [], [], [], []
    tsdf_frames = []
    for c in cams:
        F_ = frames[c]
        cl, cr = imread(F_["left"]), imread(F_["right"])
        rl, rr = rig.rectify(cl, 0), rig.rectify(cr, 1)
        gl, gr = cv2.cvtColor(rl, cv2.COLOR_BGR2GRAY), cv2.cvtColor(rr, cv2.COLOR_BGR2GRAY)
        P, col, agree, pix, hshape = sgbm_points(gl, gr, rl, rig, F_, delta, a.max_depth)
        if agree < a.min_agree:
            skipped.append((F_["idx"], round(agree, 2)))
            continue
        tsdf_frames.append((c, pix, P[:, 2].astype(np.float32), hshape, cv2.pyrDown(rl)))
        Pw = P @ Tw_ba[c][:3, :3].T + Tw_ba[c][:3, 3]
        C_ = Tw_ba[c][:3, 3]
        V = C_ - Pw
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        allP.append(Pw); allC.append(col); allV.append(V); allF.append(np.full(len(Pw), c, np.int32))
    P = np.vstack(allP); Cc = np.vstack(allC); V = np.vstack(allV); Fr = np.concatenate(allF)
    log(f"dense: {len(P)} points from {len(cams) - len(skipped)} frames; skipped (SGBM disagrees with SIFT): {skipped}")
    rep["dense"] = dict(points=int(len(P)), frames=len(cams) - len(skipped), skipped=skipped)
    key = np.floor(P / a.support_mm).astype(np.int64)
    kk = (key[:, 0] * 73856093) ^ (key[:, 1] * 19349663) ^ (key[:, 2] * 83492791)
    pair = np.unique(np.c_[kk, Fr], axis=0)
    uk, nview = np.unique(pair[:, 0], return_counts=True)
    support = nview[np.searchsorted(uk, kk)]
    keep = support >= a.min_views
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[keep]))
    pc.colors = o3d.utility.Vector3dVector(Cc[keep] / 255.0)
    pc.normals = o3d.utility.Vector3dVector(V[keep])           # carry view directions through the averaging
    pc = pc.voxel_down_sample(a.voxel)
    log(f"fused: {keep.sum()} points seen by >= {a.min_views} frames -> {len(pc.points)} after {a.voxel} mm voxels")
    # per-frame depth maps of the supported pixels, for the TSDF of the object
    depth_maps, start = [], 0
    for c, pix, zc, (hh, ww), col_img in tsdf_frames:
        k = keep[start:start + len(pix)]
        start += len(pix)
        dimg = np.zeros(hh * ww, np.float32)
        dimg[pix[k]] = zc[k]
        depth_maps.append((c, dimg.reshape(hh, ww), col_img[:hh, :ww]))
    o3d.io.write_point_cloud(str(out / f"{a.dataset}_scene_fused.ply"), pc)
    del P, Cc, V, Fr, allP, allC, allV, allF, tsdf_frames, keep

    # 7 ---------------------------------------------------------------- ground, object
    plane, inl = pc.segment_plane(10.0, 3, 5000)
    n = np.array(plane[:3])
    camc = np.array([Tw_ba[c][:3, 3] for c in cams])
    if np.mean(camc @ n + plane[3]) < 0:
        n, plane = -n, -np.array(plane)
    n /= np.linalg.norm(n)
    v = np.cross(n, [0, 0, 1.0])
    s_, c_ = np.linalg.norm(v), n[2]
    Vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    Rg = np.eye(3) + Vx + Vx @ Vx * ((1 - c_) / max(s_ ** 2, 1e-12))
    pc.rotate(Rg, center=(0, 0, 0))
    Q = np.asarray(pc.points)
    gz = np.median(Q[np.asarray(inl), 2])
    pc.translate((0, 0, -gz))
    Tg = np.eye(4); Tg[:3, :3] = Rg; Tg[2, 3] = -gz
    camc = camc @ Rg.T + [0, 0, -gz]
    Q = np.asarray(pc.points)
    # object: 3-D connected components above the ground; the one nearest the camera ring centre
    above = (Q[:, 2] > 12.0) & (Q[:, 2] < 2500)
    cell = 20.0
    q = np.floor((Q[above] - Q[above].min(0)) / cell).astype(int)
    grid = np.zeros(q.max(0) + 1, bool)
    grid[tuple(q.T)] = True
    lab, nl = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    plab = lab[tuple(q.T)]
    ring_c = np.median(camc[:, :2], axis=0)
    sizes = np.bincount(plab)
    cand = np.argsort(sizes)[::-1][:10]
    score = []
    for L in cand:
        if L == 0:
            continue
        mxy = Q[above][plab == L, :2].mean(0)
        score.append((sizes[L] / (1 + (np.linalg.norm(mxy - ring_c) / 500.0) ** 2), L))
    Lobj = max(score)[1]
    idx = np.flatnonzero(above)[plab == Lobj]
    # keep only what lies under the object's top (roof) footprint: ground speckle and neighbouring
    # structures that touch the object's group are cut off
    Qo = Q[idx]
    ztop = np.percentile(Qo[:, 2], 99.9)
    upper = Qo[Qo[:, 2] > 0.75 * ztop, :2]
    # the roof: the largest connected patch of high points (a taller neighbour, e.g. a tarp pile, is cut off)
    g0 = upper.min(0)
    qq = np.floor((upper - g0) / 20.0).astype(int)
    occ = np.zeros(qq.max(0) + 1, bool)
    occ[tuple(qq.T)] = True
    occ = ndimage.binary_closing(occ, np.ones((3, 3)))
    lab2, _ = ndimage.label(occ, np.ones((3, 3)))
    big = np.argmax(np.bincount(lab2[lab2 > 0]))
    upper = upper[lab2[tuple(qq.T)] == big].astype(np.float32)
    hull = cv2.convexHull(upper)
    inside = np.array([cv2.pointPolygonTest(hull, (float(x), float(y)), True) for x, y in Qo[:, :2]]) > -30.0
    idx = idx[inside]
    obj = pc.select_by_index(idx)
    if a.fusion == "tsdf":
        Qo = np.asarray(obj.points)
        lo_, hi_ = np.percentile(Qo, 0.05, axis=0) - 60, np.percentile(Qo, 99.95, axis=0) + 60
        lo_[2] = max(lo_[2], 0.0)
        poses_g = {c: Tg @ Tw_ba[c] for c in cams}
        Pt, Ct, Nt, info = tsdf_surface(depth_maps, poses_g, rig, lo_, hi_, a.tsdf_voxel, a.sdf_trunc)
        rep["tsdf"] = info
        hull_ok = np.array([cv2.pointPolygonTest(hull, (float(x), float(y)), True) for x, y in Pt[:, :2]]) > -30.0
        sel = hull_ok & (Pt[:, 2] > 12.0)
        obj = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(Pt[sel]))
        obj.colors = o3d.utility.Vector3dVector(Ct[sel])
        obj.normals = o3d.utility.Vector3dVector(Nt[sel])
        log(f"TSDF ({a.tsdf_voxel} mm voxels, {a.sdf_trunc} mm truncation, {info['frames']} frames): "
            f"{sel.sum()} surface points on the object")
    obj, _ = obj.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    view = np.asarray(obj.normals).copy()
    obj.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=5 * a.voxel, max_nn=40))
    nn = np.asarray(obj.normals)
    flip = (nn * view).sum(1) < 0
    nn[flip] *= -1
    obj.normals = o3d.utility.Vector3dVector(nn)
    o3d.io.write_point_cloud(str(out / f"{a.dataset}_cloud.ply"), obj)
    ext = np.ptp(np.asarray(obj.points), axis=0)
    log(f"object: {len(obj.points)} points, extent {ext.round(0)} mm -> {a.dataset}_cloud.ply")

    # 8 ---------------------------------------------------------------- mesh -> STL
    depth = int(np.clip(np.ceil(np.log2(ext.max() / (1.2 * a.voxel))), 8, 11))
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(obj, depth=depth, linear_fit=True)
    dens = np.asarray(dens)
    Vm = np.asarray(mesh.vertices)
    dist, _ = cKDTree(np.asarray(obj.points)).query(Vm, workers=-1)
    trim = max(3 * a.voxel, 5 * a.tsdf_voxel) if a.fusion == "tsdf" else 3 * a.voxel
    mesh.remove_vertices_by_mask((dist > trim) | (dens < np.quantile(dens, 0.03)) | (Vm[:, 2] < 0))
    for _ in range(2):
        tc, cn, _ = mesh.cluster_connected_triangles()
        tc, cn = np.asarray(tc), np.asarray(cn)
        mesh.remove_triangles_by_mask(cn[tc] < 0.01 * cn.max())
        mesh.remove_unreferenced_vertices()
        if len(mesh.triangles) > a.target_tris:
            mesh = mesh.simplify_quadric_decimation(a.target_tris)
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_duplicated_vertices()
        mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    o3d.io.write_triangle_mesh(str(out / f"{a.dataset}_mesh.ply"), mesh)
    o3d.io.write_triangle_mesh(str(out / f"{a.dataset}_mesh.stl"), mesh)
    tc, cn, _ = mesh.cluster_connected_triangles()
    rep["mesh"] = dict(poisson_depth=depth, triangles=len(mesh.triangles), components=len(cn),
                       extent_mm=np.ptp(np.asarray(mesh.vertices), axis=0).round(1).tolist())
    log(f"mesh: {len(mesh.triangles)} triangles, {len(cn)} component(s) -> {a.dataset}_mesh.stl")

    # camera poses (output frame)
    with open(out / f"{a.dataset}_camera_poses.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "left_image", "cx_mm", "cy_mm", "cz_mm"] + [f"r{i}{j}" for i in range(3) for j in range(3)])
        for c in cams:
            T = Tg @ Tw_ba[c]
            w.writerow([frames[c]["idx"], frames[c]["left"], *T[:3, 3].round(2), *T[:3, :3].ravel().round(6)])

    # 9 ---------------------------------------------------------------- measurements
    m = measure(np.asarray(obj.points), np.asarray(obj.normals), np.asarray(obj.colors), TRUTH.get(a.dataset))
    rep["measurements"] = m
    rep["runtime_s"] = time.time() - T0
    json.dump(rep, open(out / "report.json", "w"), indent=1, default=float)
    log("measurements:")
    for k, v_ in m.get("vs_tape", {}).items():
        log(f"   {k:20s} {v_['measured_in']:8.3f} in  vs tape {v_['tape_in']:8.3f} in  "
            f"({v_['error_in']:+.3f} in, {v_['error_pct']:+.2f} %)")
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
