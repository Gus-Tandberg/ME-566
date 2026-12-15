"""Frame-to-frame links with LoFTR (detector-free learned matching) + dense RAFT-Stereo depth.

Why: on revisits from another lap (different distance, angle, light) and on repetitive white
siding, SIFT descriptors mostly mismatch. Tested on 244 house frames paired with their best
other-lap candidate: SIFT verified 33 links, LoFTR + RAFT depth verified 103.

A link a -> b:
  1. LoFTR matches between the two rectified left images (half resolution, confidence > conf).
  2. 3D of every match in frame a from frame a's RAFT disparity (per-mount-state rectification).
  3. PnP-RANSAC (EPnP, 2 px) of those 3D points against their pixel positions in frame b.
  4. Stereo consistency in disparity units: the disparity predicted for frame b minus the measured
     one must agree within +-tol px AFTER removing the median difference. A common offset is
     allowed because a small yaw error of the rig shifts all disparities alike; the bundle
     adjustment later estimates that offset per mount state.
Matched points are stored per frame on a 2-px grid, so points matched in several links of the
same frame become one multi-view track in the bundle adjustment.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

import sfm_core as sc


def refine_two_view(R, t, pa, da, pb, db, f, cx, cy, B, off0=0.0, huber=1.0):
    """Two-view stereo bundle adjustment of one link (pose of b relative to a + the matched points).

    PnP from frame a's depth alone leaves a rotation/sideways-shift trade-off on flat, distant walls
    (a 1 deg yaw looks like a ~2 % lateral shift), which made links disagree by 1-3 deg around
    triangles of frames. Using frame b's measured disparity as well removes most of it.
    Residuals per match: (u, v, disparity) in both frames, in pixels; points live in frame a.
    A common disparity offset of frame b relative to a (rig yaw change) is a free parameter.
    Returns R, t, off, rms residual (px)."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    n = len(pa)
    Z = f * B / da
    X0 = np.column_stack([(pa[:, 0] - cx) * Z / f, (pa[:, 1] - cy) * Z / f, Z])
    rv0 = cv2.Rodrigues(R)[0].ravel()
    x0 = np.concatenate([rv0, t, [off0], X0.ravel()])

    def res(x):
        rv, tt, off = x[:3], x[3:6], x[6]
        X = x[7:].reshape(n, 3)
        za = np.maximum(X[:, 2], 1.0)
        ra = np.column_stack([f * X[:, 0] / za + cx - pa[:, 0], f * X[:, 1] / za + cy - pa[:, 1],
                              f * B / za - da])
        Xb = sc.rotate(np.tile(rv, (n, 1)), X) + tt
        zb = np.maximum(Xb[:, 2], 1.0)
        rb = np.column_stack([f * Xb[:, 0] / zb + cx - pb[:, 0], f * Xb[:, 1] / zb + cy - pb[:, 1],
                              f * B / zb - (db + off)])
        return np.concatenate([ra.ravel(), rb.ravel()])

    S = lil_matrix((6 * n, 7 + 3 * n), dtype=np.uint8)
    for k in range(n):
        S[3 * k:3 * k + 3, 7 + 3 * k:10 + 3 * k] = 1
        S[3 * n + 3 * k:3 * n + 3 * k + 3, :] = 0
        S[3 * n + 3 * k:3 * n + 3 * k + 3, 0:7] = 1
        S[3 * n + 3 * k:3 * n + 3 * k + 3, 7 + 3 * k:10 + 3 * k] = 1
    r = least_squares(res, x0, jac_sparsity=S.tocsr(), loss="huber", f_scale=huber, method="trf",
                      x_scale="jac", max_nfev=50)
    Rr = cv2.Rodrigues(r.x[:3])[0]
    rr = r.fun.reshape(-1, 3)
    return Rr, r.x[3:6].copy(), float(r.x[6]), float(np.sqrt(np.mean(np.sum(rr ** 2, 1))))


class LoftrLinker:
    def __init__(self, F, conf=0.5, min_inliers=30, tol_px=1.0, max_offset_px=6.0, max_matches=250,
                 device="cuda"):
        import kornia.feature as KF
        self.F, self.conf, self.min_inl, self.tol, self.max_off = F, conf, min_inliers, tol_px, max_offset_px
        self.max_matches = max_matches
        self.dev = device if torch.cuda.is_available() else "cpu"
        self.net = KF.LoFTR(pretrained="outdoor").to(self.dev).eval()
        self.fB = F.rig.f * F.rig.baseline_mm
        self.f, self.cx, self.cy = F.rig.f, F.rig.cx, F.rig.cy
        self._img, self._disp = {}, {}
        self.kp = [[] for _ in range(len(F))]
        self.ur = [[] for _ in range(len(F))]
        self.key = [{} for _ in range(len(F))]

    # ------------------------------------------------------------------ data
    def _load(self, fi):
        if fi not in self._img:
            disp, lr, rig = self.F.dcache.get(self.F.frames[fi], self.F.feats[fi].vcorr)
            g = cv2.cvtColor(lr, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (g.shape[1] // 2 // 8 * 8, g.shape[0] // 2 // 8 * 8), interpolation=cv2.INTER_AREA)
            self._img[fi] = torch.from_numpy(g)[None, None].float().div(255)
            d = disp - rig.doffs                    # true disparity (before any BA offset)
            d[~rig.valid_mask()] = np.nan
            self._disp[fi] = d.astype(np.float16)
        return self._img[fi], self._disp[fi]

    def preload(self, frames, verbose=True):
        for n, fi in enumerate(frames):
            self._load(fi)
            if verbose and n % 200 == 0:
                print(f"  loaded {n}/{len(frames)} frames", flush=True)

    def _point(self, fi, u, v, ur):
        k = (int(u // 2), int(v // 2))
        idx = self.key[fi].get(k)
        if idx is None:
            idx = len(self.kp[fi])
            self.key[fi][k] = idx
            self.kp[fi].append((u, v))
            self.ur[fi].append(ur)
        return idx

    # ------------------------------------------------------------------ link
    def link(self, a, b):
        ia, da = self._load(a)
        ib, db = self._load(b)
        with torch.inference_mode():
            out = self.net({"image0": ia.to(self.dev), "image1": ib.to(self.dev)})
        c = out["confidence"].cpu().numpy()
        k = c > self.conf
        if k.sum() < self.min_inl:
            return None
        sx = da.shape[1] / ia.shape[-1]
        pa = out["keypoints0"].cpu().numpy()[k] * sx
        pb = out["keypoints1"].cpu().numpy()[k] * sx
        h, w = da.shape
        ra = np.clip(np.round(pa).astype(int), 0, [w - 1, h - 1])
        rb = np.clip(np.round(pb).astype(int), 0, [w - 1, h - 1])
        dA = da[ra[:, 1], ra[:, 0]].astype(np.float64)
        dB = db[rb[:, 1], rb[:, 0]].astype(np.float64)
        ok = np.isfinite(dA) & np.isfinite(dB) & (dA > 2) & (dB > 2)
        if ok.sum() < self.min_inl:
            return None
        pa, pb, dA, dB = pa[ok], pb[ok], dA[ok], dB[ok]
        Z = self.fB / dA
        X = np.column_stack([(pa[:, 0] - self.cx) * Z / self.f, (pa[:, 1] - self.cy) * Z / self.f, Z])
        okp, rv, tv, inl = cv2.solvePnPRansac(X, pb.astype(np.float64), self.F.K, None, iterationsCount=1500,
                                              reprojectionError=2.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
        if not okp or inl is None or len(inl) < self.min_inl:
            return None
        inl = inl.ravel()
        rv, tv = cv2.solvePnPRefineLM(X[inl], pb[inl].astype(np.float64), self.F.K, None, rv, tv)
        R, t = cv2.Rodrigues(rv)[0], tv.ravel()
        Xb = X[inl] @ R.T + t
        dd = self.fB / np.maximum(Xb[:, 2], 1.0) - dB[inl]
        off = float(np.median(dd))
        good = np.abs(dd - off) < self.tol
        if good.sum() < self.min_inl or abs(off) > self.max_off:
            return None
        sel = inl[good]
        if len(sel) > self.max_matches:                 # spread the kept matches over the image
            order = np.argsort((pa[sel, 1] // 64) * 1000 + pa[sel, 0] // 64, kind="stable")
            sel = sel[order[np.linspace(0, len(sel) - 1, self.max_matches).astype(int)]]
        m, used_a, used_b = [], set(), set()
        for s in sel:
            i = self._point(a, pa[s, 0], pa[s, 1], pa[s, 0] - dA[s])
            j = self._point(b, pb[s, 0], pb[s, 1], pb[s, 0] - dB[s])
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            m.append((i, j))
        if len(m) < self.min_inl:
            return None
        e = sc.Edge(a, b, R, t, np.array(m))
        e.n_inliers, e.offset_px, e.depth_mm = int(good.sum()), off, float(np.median(Z[inl]))
        return e

    # ------------------------------------------------------------------ features for the BA
    def features(self):
        """FrameFeatures holding the linked points (kp, ur, xyz) for sc.build_tracks / bundle_adjust."""
        out = []
        for fi in range(len(self.F)):
            kp = np.array(self.kp[fi], np.float64).reshape(-1, 2)
            ur = np.array(self.ur[fi], np.float64)
            d = np.maximum(kp[:, 0] - ur, 0.5) if len(kp) else np.zeros(0)
            Z = self.fB / d if len(kp) else np.zeros(0)
            xyz = np.column_stack([(kp[:, 0] - self.cx) * Z / self.f, (kp[:, 1] - self.cy) * Z / self.f, Z]) \
                if len(kp) else np.zeros((0, 3))
            # ur passed to the BA must include the rig's base disparity offset (doffs model)
            out.append(sc.FrameFeatures(kp, ur - self.F.rig.doffs if len(kp) else ur, xyz,
                                        np.zeros((len(kp), 1), np.float32)))
        return out
