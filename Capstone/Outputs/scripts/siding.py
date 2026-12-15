"""Automatic dimensional check: measure lap-siding course height (slat height) in 3D.

The Groundtruth photos give the visible slat height of each object's siding:
    house  8.00 in   ("house slat 8 inches.jpg")
    garage 10.75 in  ("Garage slat height 10.75 inches.jpg")
    model  4.00 in   ("model slat height 4 inches.jpg")

Siding courses are horizontal and evenly spaced, so the shadow line at each course edge
creates a periodic intensity pattern on the wall. For one stereo frame we:
  1. RANSAC-fit the dominant plane to the triangulated points,
  2. project the plane's pixels onto an in-plane axis perpendicular to the courses
     (searched over a range of angles, best periodicity wins),
  3. evaluate a fine periodogram of the high-passed intensity profile against
     the metric in-plane coordinate,
  4. return the period (mm) and a peak-strength score.
Because the in-plane coordinate comes from stereo triangulation, the period directly
tests the metric scale of the reconstruction (any scale error shows up 1:1).
"""
from __future__ import annotations

import numpy as np
import cv2

SLAT_IN = {"house": 8.0, "garage": 10.75, "model": 4.0}


def dataset_object(name: str) -> str:
    for key in SLAT_IN:
        if name.startswith(key):
            return key
    raise KeyError(name)


def fit_plane_ransac(P, thresh=8.0, iters=400, rng=None):
    rng = rng or np.random.default_rng(0)
    best, best_n = None, 0
    n = len(P)
    if n < 100:
        return None
    for _ in range(iters):
        s = P[rng.choice(n, 3, replace=False)]
        nrm = np.cross(s[1] - s[0], s[2] - s[0])
        L = np.linalg.norm(nrm)
        if L < 1e-9:
            continue
        nrm /= L
        d = -nrm @ s[0]
        inl = np.abs(P @ nrm + d) < thresh
        c = int(inl.sum())
        if c > best_n:
            best_n, best = c, inl
    if best is None:
        return None
    Q = P[best]
    c = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
    nrm = vt[2]
    d = -nrm @ c
    inl = np.abs(P @ nrm + d) < thresh
    return nrm, d, inl


def periodogram(s, sig, periods):
    """Normalised amplitude of sinusoid fit at each candidate period."""
    out = np.empty(len(periods))
    for i, p in enumerate(periods):
        ph = 2 * np.pi * s / p
        out[i] = np.hypot((sig * np.cos(ph)).mean(), (sig * np.sin(ph)).mean())
    return out


def measure_frame(xyz, valid, gray, expected_mm, max_points=60000, rng=None,
                  angle_range_deg=35, return_debug=False):
    """Return dict(period_mm, strength, plane_frac, n) or None."""
    rng = rng or np.random.default_rng(0)
    v, u = np.nonzero(valid)
    if len(v) < 2000:
        return None
    if len(v) > max_points:
        k = rng.choice(len(v), max_points, replace=False)
        v, u = v[k], u[k]
    P = xyz[v, u]
    pl = fit_plane_ransac(P, thresh=max(6.0, 0.006 * np.median(P[:, 2])), rng=rng)
    if pl is None:
        return None
    nrm, d, inl = pl
    if inl.sum() < 1500:
        return None
    P, v, u = P[inl], v[inl], u[inl]
    # Signal: vertical image gradient (course edges/shadow lines are horizontal-ish)
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    sig = np.hypot(gx, gy)[v, u]
    sig = np.minimum(sig, np.percentile(sig, 99))
    sig = sig - sig.mean()
    # in-plane basis: e_up = camera -Y projected on plane, e_side = n x e_up
    up = np.array([0.0, -1.0, 0.0])
    e_up = up - (up @ nrm) * nrm
    e_up /= np.linalg.norm(e_up)
    e_side = np.cross(nrm, e_up)
    a, b = P @ e_up, P @ e_side
    lo, hi = 0.65 * expected_mm, 1.4 * expected_mm
    coarse = np.linspace(lo, hi, 90)
    best = None
    for ang in np.radians(np.arange(-angle_range_deg, angle_range_deg + 0.1, 2.5)):
        s = np.cos(ang) * a + np.sin(ang) * b
        pg = periodogram(s, sig, coarse)
        i = int(np.argmax(pg))
        if best is None or pg[i] > best[0]:
            best = (pg[i], ang, coarse[i])
    # refine angle and period finely
    _, ang0, p0 = best
    best = None
    for ang in ang0 + np.radians(np.linspace(-2.5, 2.5, 11)):
        s = np.cos(ang) * a + np.sin(ang) * b
        fine = np.linspace(p0 * 0.95, p0 * 1.05, 201)
        pg = periodogram(s, sig, fine)
        i = int(np.argmax(pg))
        if best is None or pg[i] > best[0]:
            best = (pg[i], ang, fine[i], s)
    amp, ang, period, s = best
    # strength: peak vs. median periodogram level over a wide period band (noise floor)
    wide = periodogram(s, sig, np.linspace(0.3 * expected_mm, 2.5 * expected_mm, 150))
    strength = float(amp / (np.median(wide) + 1e-9))
    span = float(np.ptp(s))
    out = dict(period_mm=float(period), strength=strength, n=int(len(s)),
               span_mm=span, courses=span / period, angle_deg=float(np.degrees(ang)),
               plane_depth_mm=float(np.median(P[:, 2])))
    if return_debug:
        out["debug"] = (v, u, s)
    return out


def ortho_patch(bgr, K, nrm, d, P_inliers, mm_per_px=1.0, max_size=3000, up=None):
    """Warp the image onto the plane: returns (ortho_gray, mask, e1, e2, origin).
    One ortho pixel = mm_per_px millimetres on the plane, so distances are metric."""
    if nrm[2] > 0:  # make normal face the camera
        nrm, d = -nrm, -d
    c0 = -d * nrm  # closest plane point to camera centre
    up = np.array([0.0, -1.0, 0.0]) if up is None else np.asarray(up, float)
    e2 = -(up - (up @ nrm) * nrm)  # image-down direction in plane
    e2 /= np.linalg.norm(e2)
    e1 = np.cross(e2, nrm)
    e1 /= np.linalg.norm(e1)
    a = (P_inliers - c0) @ e1
    b = (P_inliers - c0) @ e2
    a0, a1 = np.percentile(a, [1, 99])
    b0, b1 = np.percentile(b, [1, 99])
    W = int(min(max_size, (a1 - a0) / mm_per_px))
    H = int(min(max_size, (b1 - b0) / mm_per_px))
    if W < 50 or H < 50:
        return None
    origin = c0 + a0 * e1 + b0 * e2
    # ortho pixel (x,y) -> X = origin + x*s*e1 + y*s*e2 -> image K X
    M = K @ np.column_stack([e1 * mm_per_px, e2 * mm_per_px, origin])
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    ortho = cv2.warpPerspective(gray, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    # mask: ortho pixels supported by plane inliers
    xs = ((a - a0) / mm_per_px).astype(int)
    ys = ((b - b0) / mm_per_px).astype(int)
    keep = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
    mask = np.zeros((H, W), np.uint8)
    mask[ys[keep], xs[keep]] = 255
    k = max(3, int(25 / mm_per_px)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    return ortho, mask > 0, e1, e2, origin


def period_from_ortho(ortho, mask, expected_mm, mm_per_px=1.0, angle_range_deg=30):
    """Find course spacing: rotate the ortho image, average rows inside the mask, and
    take the strongest periodogram peak in [0.65, 1.4] x expected."""
    g = ortho.astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.5 / mm_per_px)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    h, w = g.shape
    best = None
    periods = np.linspace(0.65 * expected_mm, 1.4 * expected_mm, 300)
    for ang in np.arange(-angle_range_deg, angle_range_deg + 0.1, 1.0):
        R = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        gr = cv2.warpAffine(g, R, (w, h))
        mr = cv2.warpAffine(mask.astype(np.uint8), R, (w, h), flags=cv2.INTER_NEAREST) > 0
        sobel = np.abs(cv2.Sobel(gr, cv2.CV_32F, 0, 1, ksize=3))
        cnt = mr.sum(1)
        rows = np.nonzero(cnt > 0.2 * max(1, cnt.max()))[0]
        if len(rows) < 2 * expected_mm / mm_per_px:
            continue
        prof = (sobel * mr).sum(1)[rows] / cnt[rows]
        prof = prof - cv2.GaussianBlur(prof.reshape(-1, 1), (1, 0), sigmaX=0, sigmaY=expected_mm / mm_per_px).ravel()
        s = rows * mm_per_px
        pg = periodogram(s, prof - prof.mean(), periods)
        i = int(np.argmax(pg))
        wide = periodogram(s, prof - prof.mean(), np.linspace(0.3 * expected_mm, 2.5 * expected_mm, 120))
        score = pg[i] / (np.median(wide) + 1e-9)
        if best is None or score > best[0]:
            best = (score, ang, periods[i], s, prof)
    if best is None:
        return None
    score, ang, p, s, prof = best
    fine = np.linspace(p * 0.97, p * 1.03, 121)
    pg = periodogram(s, prof - prof.mean(), fine)
    p = fine[int(np.argmax(pg))]
    return dict(period_mm=float(p), strength=float(score), angle_deg=float(ang),
                span_mm=float(np.ptp(s)), courses=float(np.ptp(s) / p))


def measure_frame_ortho(xyz, valid, bgr, K, expected_mm, mm_per_px=1.0, rng=None,
                        return_ortho=False, max_planes=3, max_wall_normal_y=0.45,
                        up_cam=None, angle_range_deg=12):
    """up_cam: world 'up' direction expressed in this camera's frame (if known from the
    global reconstruction). Then walls are planes whose normal is perpendicular to up and
    courses are exactly horizontal, which removes most false detections."""
    up_vec = np.array([0.0, -1.0, 0.0]) if up_cam is None else np.asarray(up_cam, float)
    rng = rng or np.random.default_rng(0)
    v, u = np.nonzero(valid)
    if len(v) < 3000:
        return None
    if len(v) > 80000:
        k = rng.choice(len(v), 80000, replace=False)
        v, u = v[k], u[k]
    P = xyz[v, u]
    best = None
    remaining = np.ones(len(P), bool)
    for _ in range(max_planes):
        idx = np.nonzero(remaining)[0]
        if len(idx) < 3000:
            break
        pl = fit_plane_ransac(P[idx], thresh=max(6.0, 0.005 * np.median(P[idx, 2])), rng=rng)
        if pl is None or pl[2].sum() < 3000:
            break
        nrm, d, inl_local = pl
        inl = np.zeros(len(P), bool)
        inl[idx[inl_local]] = True
        remaining &= ~inl
        # walls only: the normal must be roughly perpendicular to the camera's vertical
        # axis (ground/roof planes have a large Y component).
        if abs(nrm @ up_vec) > max_wall_normal_y:
            continue
        op = ortho_patch(bgr, K, nrm, d, P[inl], mm_per_px, up=up_vec)
        if op is None:
            continue
        ortho, mask, *_ = op
        r = period_from_ortho(ortho, mask, expected_mm, mm_per_px, angle_range_deg=angle_range_deg)
        if r is None:
            continue
        r["plane_depth_mm"] = float(np.median(P[inl][:, 2]))
        r["plane_frac"] = float(inl.mean())
        r["normal"] = nrm.tolist()
        if return_ortho:
            r["ortho"], r["mask"] = ortho, mask
        if best is None or r["strength"] > best["strength"]:
            best = r
    return best


def robust_summary(results, expected_mm, min_strength=3.0, min_courses=3.0):
    """Median of good frames + MAD; returns dict."""
    good = [r for r in results if r and r["strength"] >= min_strength and r["courses"] >= min_courses]
    if not good:
        return dict(n_good=0)
    p = np.array([r["period_mm"] for r in good])
    med = float(np.median(p))
    mad = float(1.4826 * np.median(np.abs(p - med)))
    return dict(n_good=len(good), median_mm=med, mad_mm=mad, expected_mm=expected_mm,
                error_mm=med - expected_mm, error_pct=100 * (med / expected_mm - 1))
