"""HW5 Part 4: whole-video incremental Structure from Motion (OpenCV SIFT + own bundle adjustment).

Needs: numpy, opencv-python (>=4.5), scipy, matplotlib.  Run directly in the IDE.
Pipeline: keyframes -> SIFT -> matching + loop closure -> tracks -> incremental PnP/triangulation
-> bundle adjustment -> object selection -> comparison with the Part 3 two-view points.

EQUATIONS
 Projection:        s [u v 1]^T = K [R|t] [X Y Z 1]^T ;  camera center C = -R^T t
 RootSIFT:          d' = sqrt(d / sum(d))
 Ratio test:        keep a match if dist_1 < RATIO * dist_2 (and it is mutual)
 Epipolar:          x2n^T E x1n = 0,  E = [t]x R,  xn = K^-1 [u v 1]^T
 DLT triangulation: for each view (xn p3 - p1) Xh = 0 and (yn p3 - p2) Xh = 0, p_i = rows of [R|t];
                    Xh = right singular vector of the smallest singular value
 PnP:               min over R,t of  sum || u_i - pi(K,R,t,X_i) ||^2
 Bundle adjustment: min over all R_j,t_j,X_i of  sum rho(|| u_ij - pi(K,R_j,t_j,X_i) ||),
                    Huber: rho(a) = a^2 if a<=1 else 2a-1
 Levenberg-Marquardt, J = [A B] (A: cameras, B: points), U=A^T A, W=A^T B, V=B^T B (damped by lambda):
                    (U - W V^-1 W^T) dc = g_c - W V^-1 g_p ;  dX = V^-1 (g_p - W^T dc)
                    g = -J^T r ;  R <- exp([dw]x) R
 Pose Jacobian:     d(Xc)/d(dw) = -[R X]x,  d(Xc)/dt = I,  d(Xc)/dX = R,
                    d(u,v)/d(Xc) = [[fx/z, 0, -fx x/z^2], [0, fy/z, -fy y/z^2]]
 Scale:             |C_b - C_a| is held equal to the Part 3 baseline
 Alignment (Umeyama): min over s,Q,T of  sum || B_i - (s Q A_i + T) ||^2

OPENCV FUNCTIONS
 SIFT_create(nfeatures: max kept; contrastThreshold: lower keeps weaker features;
             edgeThreshold: higher keeps more edge-like features)
 initUndistortRectifyMap / remap / undistort: remove lens distortion (INTER_LINEAR interpolation)
 BFMatcher(NORM_L2).knnMatch(k=2): two nearest descriptors, for the ratio test
 findEssentialMat(RANSAC, prob=0.999, threshold in px)
 recoverPose: picks the R,t that puts points in front of both cameras
 solvePnPRansac(iterationsCount=1000, reprojectionError=PNP_PX, confidence=0.999, SOLVEPNP_EPNP)
 solvePnPRefineLM: nonlinear pose refinement on the inliers
 Rodrigues: rotation vector <-> matrix
"""
from pathlib import Path
from datetime import datetime
import csv
import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
# ---------------- SETTINGS ----------------
VIDEO = BASE / 'ME566 HW5 data' / 'Arducam1_orchid_360.avi'
CALIBRATION = BASE / 'camera_calibration.npz'   # ORIGINAL calibration (with distortion)
PART2 = None            # None = newest part2_results_*; must be the run Part 3 used
PART3 = None            # None = newest part3_results_*
START_FRAME, END_FRAME = 53, 4173
KEY_STEP = 10           # one keyframe every N frames (use 6 if registration has gaps)
MAX_FEATURES = 3000
RATIO = 0.75            # Lowe ratio test
WINDOW = 6              # match each keyframe to this many following keyframes
LOOP_STRIDE = 3         # loop-closure search: test every Nth keyframe
MIN_MATCHES = 30
PNP_PX = 3.0
MAX_ERR = 2.0           # final reprojection limit, px
MIN_ANGLE = 2.0         # minimum triangulation angle, deg
MIN_VIEWS = 3
SELECT_OBJECT = True    # draw an outline around the orchid on a few views
OBJECT_VIEWS = 6
MASK_FRACTION = 0.85    # point must fall inside this fraction of the outlines
REUSE_MASKS = True      # reuse part4_object_masks.npz from an earlier run


def newest(pattern, needed):
    d = [p for p in BASE.glob(pattern) if (p / needed).exists()]
    if not d:
        raise FileNotFoundError(f'No {pattern} folder containing {needed} in {BASE}')
    return max(d, key=lambda p: p.stat().st_mtime)


# ---------------- geometry ----------------
def project(X, R, t, K):
    q = X @ R.T + t
    z = q[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    return q[:, :2] / zs[:, None] * [K[0, 0], K[1, 1]] + K[:2, 2], z


def triangulate(obs, poses, K, max_err=MAX_ERR, min_views=2):
    """obs = [(image, pixel)]. Two-view hypotheses, then DLT on the inliers.
    Returns (X, inlier mask, max ray angle deg) or None."""
    n = len(obs)
    if n < min_views:
        return None
    R = np.array([poses[i][0] for i, _ in obs]); t = np.array([poses[i][1] for i, _ in obs])
    uv = np.array([p for _, p in obs])
    xn = (uv - K[:2, 2]) / [K[0, 0], K[1, 1]]
    P = np.concatenate([R, t[:, :, None]], axis=2)
    C = -np.einsum('nji,nj->ni', R, t)

    def dlt(idx):
        A = np.concatenate([xn[idx, 0, None] * P[idx, 2] - P[idx, 0],
                            xn[idx, 1, None] * P[idx, 2] - P[idx, 1]])
        h = np.linalg.svd(A, full_matrices=False)[2][-1]
        return h[:3] / h[3] if abs(h[3]) > 1e-10 else None

    def inliers(X):
        q = R @ X + t
        z = np.where(q[:, 2] > 1e-9, q[:, 2], np.nan)
        e = np.linalg.norm((q[:, :2] / z[:, None] - xn) * [K[0, 0], K[1, 1]], axis=1)
        return e <= max_err

    pairs = [(0, n - 1), (0, n // 2), (n // 2, n - 1), (n // 4, 3 * n // 4),
             (0, n // 4), (3 * n // 4, n - 1)]
    best = None
    for i, j in pairs:
        if i == j:
            continue
        X = dlt([i, j])
        if X is None:
            continue
        g = inliers(X)
        if best is None or g.sum() > best.sum():
            best = g
    if best is None or best.sum() < min_views:
        return None
    X = dlt(np.flatnonzero(best))
    if X is None:
        return None
    g = inliers(X)
    if g.sum() < min_views or g.mean() < 0.5:
        return None
    v = X - C[g]
    v /= np.linalg.norm(v, axis=1)[:, None]
    angle = np.degrees(np.arccos(np.clip((v @ v.T).min(), -1, 1)))
    return (X, g, angle) if angle >= MIN_ANGLE else None


def bundle_adjust(R, t, X, ci, pi, uv, K, fixed, iters):
    """Levenberg-Marquardt with Huber weights and the Schur complement.
    R(n,3,3), t(n,3), X(m,3); ci/pi = camera/point index of every observation."""
    n, m, k = len(R), len(X), len(uv)
    f = np.array([K[0, 0], K[1, 1]])

    def residual(R, t, X):
        q = np.einsum('kij,kj->ki', R[ci], X[pi]) + t[ci]
        z = np.maximum(q[:, 2], 1e-6)
        r = q[:, :2] / z[:, None] * f + K[:2, 2] - uv
        r[q[:, 2] <= 1e-6] = 100
        a = np.linalg.norm(r, axis=1)
        cost = np.where(a <= 1, a ** 2, 2 * a - 1).sum()
        return r, q, z, a, cost

    def blocks(B, rows, cols, shape):
        a, b = B.shape[1:]
        r = (rows[:, None, None] * a + np.arange(a)[None, :, None]).repeat(b, 2)
        c = (cols[:, None, None] * b + np.arange(b)[None, None, :]).repeat(a, 1)
        return sparse.coo_matrix((B.ravel(), (r.ravel(), c.ravel())), shape=shape).tocsr()

    lam = 1e-3
    free = np.ones(6 * n, bool)
    free[6 * fixed:6 * fixed + 6] = False
    r, q, z, a, cost = residual(R, t, X)
    for _ in range(iters):
        w = np.sqrt(1 / np.maximum(a, 1))
        Jq = np.zeros((k, 2, 3))
        Jq[:, 0, 0] = f[0] / z; Jq[:, 0, 2] = -f[0] * q[:, 0] / z ** 2
        Jq[:, 1, 1] = f[1] / z; Jq[:, 1, 2] = -f[1] * q[:, 1] / z ** 2
        Jq *= w[:, None, None]
        p = q - t[ci]                                  # R X
        S = np.zeros((k, 3, 3))                        # -[R X]_x
        S[:, 0, 1], S[:, 0, 2], S[:, 1, 2] = p[:, 2], -p[:, 1], p[:, 0]
        S -= S.transpose(0, 2, 1)
        A = np.concatenate([Jq @ S, Jq], axis=2)
        B = Jq @ R[ci]
        rw = r * w[:, None]
        JA = blocks(A, np.arange(k), ci, (2 * k, 6 * n))
        JB = blocks(B, np.arange(k), pi, (2 * k, 3 * m))
        U = (JA.T @ JA).tocsr(); W = (JA.T @ JB).tocsr()
        V = np.zeros((m, 3, 3)); np.add.at(V, pi, B.transpose(0, 2, 1) @ B)
        ga = -(JA.T @ rw.ravel()); gb = -(JB.T @ rw.ravel())
        d = np.arange(3)
        Vd = V.copy(); Vd[:, d, d] = Vd[:, d, d] * (1 + lam) + 1e-6
        Vi = blocks(np.linalg.inv(Vd), np.arange(m), np.arange(m), (3 * m, 3 * m))
        Ud = U + sparse.diags(lam * U.diagonal() + 1e-6)
        Sc = (Ud - W @ Vi @ W.T).tocsr()[free][:, free]
        da = np.zeros(6 * n)
        da[free] = spsolve(Sc.tocsc(), (ga - W @ (Vi @ gb))[free])
        db = Vi @ (gb - W.T @ da)
        da6 = da.reshape(n, 6)
        R2 = np.array([cv2.Rodrigues(v[:3])[0] @ Ri for v, Ri in zip(da6, R)])
        t2, X2 = t + da6[:, 3:], X + db.reshape(m, 3)
        new = residual(R2, t2, X2)
        if new[-1] < cost:
            small = (cost - new[-1]) < 1e-4 * cost
            R, t, X = R2, t2, X2
            r, q, z, a, cost = new
            lam = max(lam / 5, 1e-6)
            if small:
                break
        else:
            lam *= 10
    return R, t, X


# ---------------- features and matching ----------------
def extract(video, K, dist, wanted):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {video}')
    sift = cv2.SIFT_create(nfeatures=MAX_FEATURES, contrastThreshold=0.01, edgeThreshold=12)
    feats, n, maps = {}, 0, None
    last = max(wanted)
    while n <= last:
        if not cap.grab():
            break
        if n in wanted:
            im = cap.retrieve()[1]
            if maps is None:
                maps = cv2.initUndistortRectifyMap(K, dist, None, K, im.shape[1::-1], cv2.CV_16SC2)
            im = cv2.remap(im, *maps, cv2.INTER_LINEAR)
            kp, des = sift.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None)
            if des is not None and len(kp) >= 50:
                order = np.argsort([-p.size for p in kp])       # large features first
                xy = np.array([kp[i].pt for i in order])
                # RootSIFT descriptor
                d = des[order]; d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-7))
                ij = np.clip(np.rint(xy).astype(int), 0, np.array(im.shape[1::-1]) - 1)
                feats[n] = (xy, d.astype(np.float32), im[ij[:, 1], ij[:, 0], ::-1])
                if len(feats) % 50 == 0:
                    print(f'  features: {len(feats)} keyframes (frame {n})', flush=True)
        n += 1
    cap.release()
    return feats


def match(da, db):
    bf = cv2.BFMatcher(cv2.NORM_L2)
    def good(a, b):
        return {m.queryIdx: m.trainIdx for m, s in (p for p in bf.knnMatch(a, b, k=2) if len(p) == 2)
                if m.distance < RATIO * s.distance}
    f, r = good(da, db), good(db, da)
    return np.array([(i, j) for i, j in f.items() if r.get(j) == i], int).reshape(-1, 2)


def verify(fa, fb, K):
    m = match(fa[1], fb[1])
    if len(m) < MIN_MATCHES:
        return None
    E, mask = cv2.findEssentialMat(fa[0][m[:, 0]], fb[0][m[:, 1]], K, cv2.RANSAC, 0.999, 1.5)
    if E is None or mask.sum() < MIN_MATCHES:
        return None
    return m[mask.ravel() > 0]


def match_all(F, K, extra):
    N = len(F)
    cand = {(i, j) for i in range(N) for j in range(i + 1, min(N, i + WINDOW + 1))} | extra
    out = {}
    for c, (i, j) in enumerate(sorted(cand)):
        m = verify(F[i], F[j], K)
        if m is not None:
            out[i, j] = m
        if c % 200 == 0:
            print(f'  matching {c}/{len(cand)}', flush=True)
    print('  loop-closure search...', flush=True)
    loops = 0
    for i in range(0, N, LOOP_STRIDE):
        scores = [(len(match(F[i][1][:500], F[j][1][:500])), j)
                  for j in range(i + WINDOW + 1, N, LOOP_STRIDE)]
        for s, j in sorted(scores, reverse=True)[:4]:
            if s >= 20:
                m = verify(F[i], F[j], K)
                if m is not None:
                    out[i, j] = m; loops += 1
    print(f'  {len(out)} verified pairs, {loops} loop-closure pairs')
    return out


def build_tracks(matches):
    parent = {}
    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for (i, j), m in matches.items():
        for a, b in m:
            parent[find((i, int(a)))] = find((j, int(b)))
    groups = {}
    for node in list(parent):
        groups.setdefault(find(node), []).append(node)
    # A physical point appears once per image; discard conflicting tracks.
    return [sorted(g) for g in groups.values() if len(g) >= 2 and len({i for i, _ in g}) == len(g)]


# ---------------- incremental SfM ----------------
class Model:
    def __init__(self, F, tracks, K, a, b):
        self.F, self.tracks, self.K, self.a, self.b = F, tracks, K, a, b
        self.poses, self.X, self.good = {}, {}, {}
        self.of_image = [[] for _ in F]
        for k, tr in enumerate(tracks):
            for i, f in tr:
                self.of_image[i].append((k, f))

    def obs(self, k):
        return [(i, self.F[i][0][f]) for i, f in self.tracks[k] if i in self.poses]

    def add_points(self, keys):
        for k in keys:
            o = self.obs(k)
            res = triangulate(o, self.poses, self.K, 4.0)
            if res:
                self.X[k] = res[0]
                self.good[k] = {i for (i, _), g in zip(o, res[1]) if g}

    def register(self, i):
        c = [(k, f) for k, f in self.of_image[i] if k in self.X]
        if len(c) < 20:
            return False
        P = np.array([self.X[k] for k, _ in c]); uv = np.array([self.F[i][0][f] for _, f in c])
        ok, r, t, inl = cv2.solvePnPRansac(P, uv, self.K, None, iterationsCount=1000,
                                           reprojectionError=PNP_PX, confidence=0.999,
                                           flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < 20 or len(inl) / len(c) < 0.2:
            return False
        j = inl.ravel()
        r, t = cv2.solvePnPRefineLM(P[j], uv[j], self.K, None, r, t)
        self.poses[i] = (cv2.Rodrigues(r)[0], t.ravel())
        for q in j:
            self.good[c[q][0]].add(i)
        return True

    def optimize(self, iters=10):
        cams = sorted(self.poses); cid = {c: n for n, c in enumerate(cams)}
        keys, ci, pi, uv = [], [], [], []
        for k in self.X:
            o = [(i, f) for i, f in self.tracks[k] if i in self.good[k]]
            if len(o) < 2:
                continue
            for i, f in o:
                ci.append(cid[i]); pi.append(len(keys)); uv.append(self.F[i][0][f])
            keys.append(k)
        R, t, X = bundle_adjust(np.array([self.poses[c][0] for c in cams]),
                                np.array([self.poses[c][1] for c in cams]),
                                np.array([self.X[k] for k in keys]), np.array(ci), np.array(pi),
                                np.array(uv), self.K, cid[self.a], iters)
        # Camera a is the origin; restore the seed baseline length (fixes the free scale).
        Ra, ta = self.poses[self.a]
        s = self.baseline / np.linalg.norm(-R[cid[self.b]].T @ t[cid[self.b]] + Ra.T @ ta)
        self.poses = {c: (R[n], t[n] * s) for n, c in enumerate(cams)}
        self.X = {k: X[n] * s for n, k in enumerate(keys)}
        # Re-evaluate every observation against the updated model.
        for k in list(self.X):
            o = self.obs(k)
            Rr = np.array([self.poses[i][0] for i, _ in o]); tt = np.array([self.poses[i][1] for i, _ in o])
            q = Rr @ self.X[k] + tt
            e = np.linalg.norm(q[:, :2] / q[:, 2:] * [self.K[0, 0], self.K[1, 1]] + self.K[:2, 2]
                               - np.array([p for _, p in o]), axis=1)
            self.good[k] = {i for (i, _), er, z in zip(o, e, q[:, 2]) if er <= 4 and z > 0}
            if len(self.good[k]) < 2:
                del self.X[k], self.good[k]

    def run(self, matches, baseline):
        a, b = self.a, self.b
        m = matches.get((a, b))
        if m is None or len(m) < 80:
            # Fall back to the pair with many matches and good parallax.
            def score(p):
                i, j = p
                d = np.linalg.norm(self.F[i][0][matches[p][:, 0]] - self.F[j][0][matches[p][:, 1]], axis=1)
                return len(d) * min(np.median(d), 100)
            a, b = max(matches, key=score)
            self.a, self.b, m = a, b, matches[a, b]
            print('  Part 3 pair too weak for SIFT initialisation; using another pair')
        x, y = self.F[a][0][m[:, 0]], self.F[b][0][m[:, 1]]
        E, mask = cv2.findEssentialMat(x, y, self.K, cv2.RANSAC, 0.999, 1.0)
        _, R, t, _ = cv2.recoverPose(E[:3], x, y, self.K, mask=mask)
        self.baseline = baseline
        self.poses = {a: (np.eye(3), np.zeros(3)), b: (R, t.ravel() * baseline)}
        self.add_points([k for k, _ in self.of_image[a]])
        self.optimize()
        failed, last_ba, last_stall = {}, 2, -1
        while True:
            todo = [(sum(k in self.X for k, _ in self.of_image[i]), i)
                    for i in range(len(self.F)) if i not in self.poses]
            progressed = False
            for count, i in sorted(todo, reverse=True):
                if count < 20:
                    break
                if failed.get(i, 0) * 1.1 >= count:
                    continue
                if self.register(i):
                    self.add_points([k for k, _ in self.of_image[i] if k not in self.X])
                    progressed = True
                    break
                failed[i] = count
            if not progressed:
                if len(self.poses) == last_stall:
                    break
                # Stalled: refine, add newly possible points, then retry every image.
                last_stall, failed = len(self.poses), {}
                self.optimize(20)
                self.add_points([k for k in range(len(self.tracks)) if k not in self.X])
                continue
            n = len(self.poses)
            if n >= min(last_ba * 1.25, last_ba + 25) or n < 8:
                self.optimize(); last_ba = n
                self.add_points([k for k in range(len(self.tracks)) if k not in self.X])
                print(f'  registered {n}/{len(self.F)} keyframes, {len(self.X)} points', flush=True)
        for _ in range(2):
            self.add_points(range(len(self.tracks)))
            self.optimize(25)


# ---------------- object selection ----------------
def draw_outline(im, title):
    s = min(1, 1200 / im.shape[1], 800 / im.shape[0])
    view0 = cv2.resize(im, None, fx=s, fy=s)
    pts = []
    def mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN: pts.append((x, y))
        elif ev == cv2.EVENT_RBUTTONDOWN and pts: pts.pop()
    win = 'Outline orchid + pot'
    cv2.namedWindow(win); cv2.setMouseCallback(win, mouse)
    while True:
        v = view0.copy()
        if pts: cv2.polylines(v, [np.array(pts)], len(pts) > 2, (0, 255, 255), 2)
        cv2.putText(v, title + ' | click outline, Enter=accept, S=skip', (10, 25), 0, .6, (0, 255, 255), 2)
        cv2.imshow(win, v)
        key = cv2.waitKey(30) & 255
        if key in (10, 13) and len(pts) > 2: break
        if key == ord('s'): pts.clear(); break
    cv2.destroyWindow(win)
    if not pts:
        return None
    mask = np.zeros(im.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.rint(np.array(pts) / s).astype(np.int32)], 255)
    return mask


def get_masks(frame_numbers, K, dist):
    store = BASE / 'part4_object_masks.npz'
    if REUSE_MASKS and store.exists():
        d = np.load(store)
        return {int(k): d[k] for k in d.files}
    cap, masks = cv2.VideoCapture(str(VIDEO)), {}
    for c, n in enumerate(frame_numbers):
        cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        ok, im = cap.read()
        if ok:
            m = draw_outline(cv2.undistort(im, K, dist), f'View {c + 1}/{len(frame_numbers)}')
            if m is not None:
                masks[n] = m
    cap.release()
    if masks:
        np.savez_compressed(store, **{str(k): v for k, v in masks.items()})
    return masks


def select_object(X, poses, frame_of, masks, K):
    inside = np.zeros(len(X)); seen = np.zeros(len(X))
    index = {f: i for i, f in enumerate(frame_of)}
    for n, mask in masks.items():
        if n not in index or index[n] not in poses:
            continue
        uv, z = project(X, *poses[index[n]], K)
        p = np.rint(uv).astype(int)
        ok = (z > 0) & (p >= 0).all(1) & (p[:, 0] < mask.shape[1]) & (p[:, 1] < mask.shape[0])
        seen += z > 0
        inside[ok] += mask[p[ok, 1], p[ok, 0]] > 0
    return (seen > 0) & (inside >= MASK_FRACTION * seen)


def auto_object(X, poses):
    """Fallback: sphere around the point closest to all optical axes."""
    A = np.zeros((3, 3)); b = np.zeros(3); C = []
    for R, t in poses.values():
        c, d = -R.T @ t, R[2]
        M = np.eye(3) - np.outer(d, d)
        A += M; b += M @ c; C.append(c)
    centre = np.linalg.solve(A, b)
    radius = 0.35 * np.median(np.linalg.norm(np.array(C) - centre, axis=1))
    return np.linalg.norm(X - centre, axis=1) < radius


def write_ply(path, X, col):
    with open(path, 'w') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(X)}\nproperty float x\nproperty float y\n'
                'property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for p, c in zip(X, col):
            f.write('%.6f %.6f %.6f %d %d %d\n' % (*p, *c))


def main():
    cv2.setRNGSeed(12345)
    p3 = Path(PART3) if PART3 else newest('part3_results_*', 'two_view_geometry.npz')
    p2 = Path(PART2) if PART2 else newest('part2_results_*', 'tracks.csv')
    with np.load(CALIBRATION) as c:
        K, dist = c['camera_matrix'].astype(float), c['distortion_coefficients']
    with np.load(p3 / 'two_view_geometry.npz') as s:
        fa, fb = map(int, s['frames'])
        t3 = s['t'].ravel(); R3 = s['R']
        ids3, X3, orch3 = s['point_ids'], s['points3d'], s['orchid'].astype(bool)
        if not np.allclose(K, s['K']):
            raise ValueError('Calibration differs from the one used in Part 3')
    p2tracks = {}
    wanted_ids = set(map(int, ids3))
    with open(p2 / 'tracks.csv', newline='') as f:
        for r in csv.DictReader(f):
            if int(r['point_id']) in wanted_ids:
                p2tracks.setdefault(int(r['point_id']), {})[int(r['frame'])] = (float(r['x_px']), float(r['y_px']))
    for pid, X in zip(ids3, X3):
        uv, _ = project(X[None], np.eye(3), np.zeros(3), K)
        if int(pid) not in p2tracks or np.linalg.norm(uv[0] - p2tracks[int(pid)][fa]) > 5:
            raise ValueError('Part 2 tracks do not match the Part 3 run; set PART2 and PART3 explicitly')

    # Keyframes: regular samples + the seed pair + extra frames covering the Part 3 tracks.
    span = sorted({n for tr in p2tracks.values() for n in tr})
    extra_frames = span[::max(5, len(span) // 60)]
    wanted = set(range(START_FRAME, END_FRAME + 1, KEY_STEP)) | {fa, fb} | set(extra_frames)
    out = BASE / ('part4_results_' + datetime.now().strftime('%Y%m%d_%H%M%S')); out.mkdir()
    print('1/5 Extracting SIFT features')
    feats = extract(VIDEO, K, dist, wanted)
    frame_of = sorted(feats); F = [feats[n] for n in frame_of]
    a, b = frame_of.index(fa), frame_of.index(fb)
    print('2/5 Matching')
    matches = match_all(F, K, {(a, b)})
    tracks = build_tracks(matches)
    print(f'3/5 Incremental SfM with {len(tracks)} tracks')
    model = Model(F, tracks, K, a, b)
    model.run(matches, float(np.linalg.norm(t3)))
    poses = model.poses

    print('4/5 Filtering and object selection')
    keys, X, col, rms, views, angles = [], [], [], [], [], []
    sq = []
    for k, P in model.X.items():
        o = [(i, f) for i, f in tracks[k] if i in model.good[k]]
        if len(o) < MIN_VIEWS:
            continue
        err, C = [], []
        for i, f in o:
            uv, _ = project(P[None], *poses[i], K)
            err.append(np.linalg.norm(uv[0] - F[i][0][f]))
            C.append(-poses[i][0].T @ poses[i][1])
        err = np.array(err)
        v = P - np.array(C); v /= np.linalg.norm(v, axis=1)[:, None]
        angle = np.degrees(np.arccos(np.clip((v @ v.T).min(), -1, 1)))
        e = np.sqrt(np.mean(err ** 2))
        if e > MAX_ERR or angle < MIN_ANGLE:
            continue
        keys.append(k); X.append(P); rms.append(e); views.append(len(o)); angles.append(angle)
        sq.extend(err ** 2)
        col.append(np.mean([F[i][2][f] for i, f in o], axis=0))
    X, col = np.array(X), np.array(col, np.uint8)
    if len(X) < 20:
        raise RuntimeError('Reconstruction failed; try KEY_STEP = 5')
    masks = {}
    if SELECT_OBJECT:
        reg = [frame_of[i] for i in sorted(poses)]
        pick = [reg[int(q)] for q in np.linspace(0, len(reg) - 1, OBJECT_VIEWS, endpoint=False)]
        masks = get_masks(pick, K, dist)
    obj = select_object(X, poses, frame_of, masks, K) if masks else auto_object(X, poses)
    if obj.sum() > 20:                       # statistical outlier removal (8 nearest neighbours)
        ids = np.flatnonzero(obj)
        d = cKDTree(X[ids]).query(X[ids], k=9)[0][:, 1:].mean(1)
        obj[ids[d > np.median(d) + 6 * np.median(np.abs(d - np.median(d)))]] = False
    write_ply(out / 'cloud_all.ply', X, col)
    write_ply(out / 'cloud_object.ply', X[obj], col[obj])
    with open(out / 'reconstructed_points.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['x', 'y', 'z', 'r', 'g', 'b', 'views', 'rms_px', 'angle_deg', 'object'])
        for row in zip(X, col, views, rms, angles, obj):
            w.writerow([*row[0], *row[1], row[2], row[3], row[4], int(row[5])])
    with open(out / 'camera_poses.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['frame', 'cx', 'cy', 'cz'] + [f'R{i}{j}' for i in range(3) for j in range(3)] + ['tx', 'ty', 'tz'])
        for i in sorted(poses):
            R, t = poses[i]; w.writerow([frame_of[i], *(-R.T @ t), *R.ravel(), *t])

    print('5/5 Comparison with Part 3')
    byframe = {n: i for i, n in enumerate(frame_of) if i in poses}
    rows = []
    for pid, X2, isobj in zip(ids3, X3, orch3):
        o = [(byframe[n], np.array(uv)) for n, uv in sorted(p2tracks[int(pid)].items()) if n in byframe]
        res = triangulate(o, poses, K, MAX_ERR, MIN_VIEWS) if len(o) >= MIN_VIEWS else None
        if not res:
            continue
        Xm, g, _ = res
        e2, em = [], []
        for (i, uv), keep in zip(o, g):
            if keep:
                e2.append(np.sum((project(X2[None], *poses[i], K)[0][0] - uv) ** 2))
                em.append(np.sum((project(Xm[None], *poses[i], K)[0][0] - uv) ** 2))
        rows.append([int(pid), int(isobj), *X2, *Xm, np.linalg.norm(Xm - X2), np.sqrt(np.mean(e2)),
                     np.sqrt(np.mean(em)), int(g.sum()), len(o)])
    with open(out / 'comparison.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['point_id', 'orchid', 'two_x', 'two_y', 'two_z', 'multi_x', 'multi_y', 'multi_z', 'difference',
                    'two_view_rms_px', 'multi_view_rms_px', 'inlier_views', 'views'])
        w.writerows(rows)
    comp = 'No Part 3 points could be triangulated from three or more registered views.'
    if len(rows) >= 3:
        r = np.array(rows); A, B, d = r[:, 2:5], r[:, 5:8], r[:, 8]
        # Best similarity transform (Umeyama) A -> B separates frame/scale offsets from shape change.
        A0, B0 = A - A.mean(0), B - B.mean(0)
        U, S, Vt = np.linalg.svd(B0.T @ A0)
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
        scale = np.trace(np.diag(S) @ D) / np.sum(A0 ** 2)
        res = np.linalg.norm(B0 - scale * A0 @ (U @ D @ Vt).T, axis=1)
        dR = np.degrees(np.arccos(np.clip((np.trace(poses[model.b][0] @ R3.T) - 1) / 2, -1, 1))) if model.b == b else np.nan
        comp = (f'Compared points: {len(rows)} of {len(ids3)}\nMedian 3D difference: {np.median(d):.4f}\n'
                f'RMS 3D difference: {np.sqrt(np.mean(d ** 2)):.4f}\n'
                f'RMS after similarity alignment: {np.sqrt(np.mean(res ** 2)):.4f} (scale {scale:.4f})\n'
                f'Median reprojection RMS over the same frames: two-view {np.median(r[:, 9]):.3f} px, '
                f'multi-view {np.median(r[:, 10]):.3f} px\nRotation difference of second seed camera: {dR:.3f} deg')
        fig, axs = plt.subplots(1, 3, figsize=(14, 5))
        for ax, (j, k) in zip(axs, [(0, 1), (0, 2), (2, 1)]):
            ax.scatter(A[:, j], A[:, k], s=10, label='Two-view'); ax.scatter(B[:, j], B[:, k], s=10, label='Multi-view')
            ax.plot(np.c_[A[:, j], B[:, j]].T, np.c_[A[:, k], B[:, k]].T, c='gray', lw=.5)
            ax.set(xlabel='XYZ'[j], ylabel='XYZ'[k]); ax.set_aspect('equal', adjustable='datalim')
        axs[0].legend(); fig.tight_layout(); fig.savefig(out / 'comparison.png', dpi=180); plt.close(fig)

    # Plot frame with Z up: up = average of the cameras' image-up directions.
    up = -np.mean([R[1] for R, _ in poses.values()], axis=0); up /= np.linalg.norm(up)
    e1 = np.cross(up, [0, 0, 1.]); e1 /= np.linalg.norm(e1)
    M = np.array([e1, np.cross(up, e1), up])
    C = np.array([-poses[i][0].T @ poses[i][1] for i in sorted(poses)])
    centre = np.median(X[obj], axis=0) if obj.any() else np.median(X, axis=0)
    P, Cp = (X[obj] - centre) @ M.T, (C - centre) @ M.T
    if len(P):
        fig = plt.figure(figsize=(16, 5))
        for n, az in enumerate([0, 90, 180, 270]):
            ax = fig.add_subplot(1, 4, n + 1, projection='3d')
            ax.scatter(*P.T, c=col[obj] / 255, s=2); ax.view_init(15, az); ax.set_title(f'Azimuth {az}')
            ax.set_box_aspect(np.maximum(np.ptp(P, axis=0), 1e-6))
        fig.tight_layout(); fig.savefig(out / 'object_views.png', dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(Cp[:, 0], Cp[:, 1], c=[frame_of[i] for i in sorted(poses)], s=8)
    ax.scatter(0, 0, marker='*', c='red', s=150, label='Object'); ax.legend(); ax.set_aspect('equal')
    ax.set_title('Camera path, top view (color = frame)'); fig.savefig(out / 'camera_path.png', dpi=180); plt.close(fig)
    az = np.sort(np.degrees(np.arctan2(Cp[:, 1], Cp[:, 0])))
    coverage = 360 - np.max(np.diff(np.r_[az, az[0] + 360]))
    report = (f'Seed frames: {frame_of[model.a]}, {frame_of[model.b]}\nKeyframes registered: {len(poses)}/{len(F)}\n'
              f'Angular coverage around object: {coverage:.0f} deg\nAll points: {len(X)}\nObject points: {obj.sum()}\n'
              f'RMS reprojection error: {np.sqrt(np.mean(sq)):.3f} px\nUnits: same as Part 3\n\n{comp}\n')
    (out / 'summary.txt').write_text(report)
    print(report, f'\nResults in {out}')


if __name__ == '__main__':
    main()
