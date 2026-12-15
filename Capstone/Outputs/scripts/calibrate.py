"""Stereo calibration from all 5 checkerboard sessions in Calibrations/.

Run:  .venv\\Scripts\\python scripts\\calibrate.py
Output: outputs/00_calibration/stereo_calibration.npz (+ report, per-pair errors, rectified preview)

Improvements over the earlier calibration:
  * corner detections cached (fast re-runs)
  * iterative rejection of outlier views (handheld board moved between the two exposures,
    motion blur, misdetections) using the held-fixed rig prediction error
  * final joint refinement of intrinsics + extrinsics
  * distortion model chosen automatically (5-coeff vs rational 8-coeff) by held-out error
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import RUN_DIRS, CALIB_DIR, DATA_CALIB_FILE, ALIGN_DIR  # noqa: E402
from common import CAL_DIR, OUT_DIR, list_pairs, read_image  # noqa: E402

BOARD = (10, 7)           # inner corners (cols, rows)
SQUARE_MM = 23.38
OUT = CALIB_DIR
CACHE = OUT / "corner_cache.npz"
REJECT_FACTOR = 3.0       # reject views whose error > factor * median
REJECT_FLOOR_PX = 0.75    # ... but never below this absolute error
TERM = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-9)

OBJ = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
OBJ[:, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2) * SQUARE_MM


def detect(gray):
    ok, c = cv2.findChessboardCornersSB(gray, BOARD, cv2.CALIB_CB_NORMALIZE_IMAGE |
                                        cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_EXHAUSTIVE)
    if not ok:
        ok, c = cv2.findChessboardCorners(gray, BOARD, cv2.CALIB_CB_ADAPTIVE_THRESH |
                                          cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            return None
        c = cv2.cornerSubPix(gray, c, (7, 7), (-1, -1), TERM)
    return c.reshape(-1, 1, 2).astype(np.float32)


def collect():
    cache = dict(np.load(CACHE, allow_pickle=True)) if CACHE.exists() else {}
    recs, size, changed = [], None, False
    for s in range(1, 6):
        folder = CAL_DIR / f"Cal {s}"
        # Calibration folders: cam0 = Ardu1 = LEFT, cam1 = Ardu2 = RIGHT
        for p in list_pairs(folder, "cam0", "cam1", max_sync_ms=1e9):
            key = f"S{s}_{p.index}"
            if key in cache:
                lc, rc, wh = cache[key]
            else:
                gl = read_image(p.left, cv2.IMREAD_GRAYSCALE)
                gr = read_image(p.right, cv2.IMREAD_GRAYSCALE)
                if gl is None or gr is None or gl.shape != gr.shape:
                    lc = rc = wh = None
                else:
                    lc, rc, wh = detect(gl), detect(gr), gl.shape[::-1]
                cache[key] = np.array([lc, rc, wh], dtype=object)
                changed = True
                print(f"  {key}: left={'ok' if lc is not None else '--'} right={'ok' if rc is not None else '--'}",
                      flush=True)
            if lc is None or rc is None:
                continue
            size = size or tuple(wh)
            if tuple(wh) != size:
                continue
            recs.append(dict(key=key, session=s, left=lc, right=rc, sync=p.sync_ms))
    if changed:
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE, **cache)
    return recs, size


def rot_angle(R):
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def mono(points, size, flags):
    rms, K, D, rv, tv, _, _, per = cv2.calibrateCameraExtended(
        [OBJ] * len(points), points, size, None, None, flags=flags, criteria=TERM)
    return rms, K, D, per.ravel()


def fix_order(recs, KL, DL, KR, DR):
    """Resolve the 180-degree corner ordering ambiguity: pick the right-image ordering whose
    implied rig rotation is smallest (true rig rotation is a few degrees)."""
    for r in recs:
        _, rvl, tvl = cv2.solvePnP(OBJ, r["left"], KL, DL)
        Rl = cv2.Rodrigues(rvl)[0]
        best = None
        for cand in (r["right"], r["right"][::-1].copy()):
            _, rvr, _ = cv2.solvePnP(OBJ, cand, KR, DR)
            ang = rot_angle(cv2.Rodrigues(rvr)[0] @ Rl.T)
            if best is None or ang < best[0]:
                best = (ang, cand)
        r["right"] = best[1]


def rig_errors(recs, m):
    """Per pair: RMS of right corners predicted from the LEFT board pose and the rig model."""
    out = []
    for r in recs:
        _, rv, tv = cv2.solvePnP(OBJ, r["left"], m["KL"], m["DL"])
        Rl = cv2.Rodrigues(rv)[0]
        Rr, tr = m["R"] @ Rl, m["R"] @ tv + m["T"]
        proj = cv2.projectPoints(OBJ, cv2.Rodrigues(Rr)[0], tr, m["KR"], m["DR"])[0]
        out.append(float(np.sqrt(np.mean(np.sum((proj - r["right"]) ** 2, axis=2)))))
    return np.array(out)


def fit(recs, size, flags, joint=True):
    L = [r["left"] for r in recs]
    Rt = [r["right"] for r in recs]
    rl, KL, DL, _ = mono(L, size, flags)
    rr, KR, DR, _ = mono(Rt, size, flags)
    rms, KL, DL, KR, DR, R, T, E, F = cv2.stereoCalibrate(
        [OBJ] * len(recs), L, Rt, KL, DL, KR, DR, size, flags=cv2.CALIB_FIX_INTRINSIC | flags,
        criteria=TERM)
    m = dict(rms=rms, KL=KL, DL=DL, KR=KR, DR=DR, R=R, T=T, E=E, F=F, mono=(rl, rr))
    if joint:
        rms2, KL2, DL2, KR2, DR2, R2, T2, E2, F2 = cv2.stereoCalibrate(
            [OBJ] * len(recs), L, Rt, KL.copy(), DL.copy(), KR.copy(), DR.copy(), size,
            flags=cv2.CALIB_USE_INTRINSIC_GUESS | flags, criteria=TERM)
        m.update(rms=rms2, KL=KL2, DL=DL2, KR=KR2, DR=DR2, R=R2, T=T2, E=E2, F=F2)
    return m


def robust_fit(recs, size, flags, verbose=True):
    """Iteratively fit and drop outlier pairs (mono reprojection + rig prediction)."""
    active = list(recs)
    for it in range(8):
        # mono outliers
        rl, KL, DL, pl = mono([r["left"] for r in active], size, flags)
        rr, KR, DR, pr = mono([r["right"] for r in active], size, flags)
        fix_order(active, KL, DL, KR, DR)
        m = fit(active, size, flags, joint=False)
        err = rig_errors(active, m)
        bad = set()
        for arr in (pl, pr, err):
            thr = max(REJECT_FACTOR * np.median(arr), REJECT_FLOOR_PX)
            bad |= {i for i, e in enumerate(arr) if e > thr}
        if verbose:
            print(f"  iter {it}: {len(active)} pairs, mono rms {rl:.3f}/{rr:.3f}, stereo rms {m['rms']:.3f}, "
                  f"rig-pred median {np.median(err):.3f} max {err.max():.3f}, rejecting {len(bad)}")
        if not bad:
            break
        active = [r for i, r in enumerate(active) if i not in bad]
    return active


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Detecting checkerboards (cached after first run)...")
    recs, size = collect()
    print(f"{len(recs)} pairs with both boards detected; image size {size}")

    rng = np.random.default_rng(0)
    idx = rng.permutation(len(recs))
    hold = set(idx[: max(10, len(recs) // 7)].tolist())

    results = {}
    for name, flags in (("k5", 0), ("rational", cv2.CALIB_RATIONAL_MODEL)):
        print(f"\nModel '{name}': robust fit on training split")
        train = robust_fit([r for i, r in enumerate(recs) if i not in hold], size, flags)
        m = fit(train, size, flags)
        test = [dict(r) for i, r in enumerate(recs) if i in hold]
        fix_order(test, m["KL"], m["DL"], m["KR"], m["DR"])
        e = rig_errors(test, m)
        # robust held-out score: ignore gross outliers (moved board) the same way training does
        e_in = e[e < max(REJECT_FACTOR * np.median(e), REJECT_FLOOR_PX)]
        score = float(np.sqrt(np.mean(e_in ** 2)))
        print(f"  held-out rig prediction RMS (inliers {len(e_in)}/{len(e)}): {score:.3f} px, "
              f"baseline {np.linalg.norm(m['T']):.2f} mm")
        results[name] = (score, flags)

    best = min(results, key=lambda k: results[k][0])
    flags = results[best][1]
    print(f"\nUsing distortion model '{best}'. Final robust fit on all pairs...")
    final = robust_fit(recs, size, flags)
    m = fit(final, size, flags)
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        m["KL"], m["DL"], m["KR"], m["DR"], size, m["R"], m["T"],
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    np.savez(OUT / "stereo_calibration.npz", KL=m["KL"], DL=m["DL"], KR=m["KR"], DR=m["DR"],
             R=m["R"], T=m["T"], E=m["E"], F=m["F"], R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
             roi1=roi1, roi2=roi2, image_size=np.array(size), model=best,
             stereo_rms=m["rms"], n_pairs=len(final))

    # per-pair audit for everything
    allrecs = [dict(r) for r in recs]
    fix_order(allrecs, m["KL"], m["DL"], m["KR"], m["DR"])
    errs = rig_errors(allrecs, m)
    used = {r["key"] for r in final}
    with (OUT / "per_pair_errors.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pair", "session", "sync_ms", "rig_prediction_rms_px", "used"])
        for r, e in zip(allrecs, errs):
            w.writerow([r["key"], r["session"], r["sync"], f"{e:.4f}", r["key"] in used])

    # epipolar check on used pairs (rectified y difference)
    ey = []
    for r in allrecs:
        if r["key"] not in used:
            continue
        ul = cv2.undistortPoints(r["left"], m["KL"], m["DL"], R=R1, P=P1)
        ur = cv2.undistortPoints(r["right"], m["KR"], m["DR"], R=R2, P=P2)
        ey.append((ul - ur)[..., 1].ravel())
    ey = np.concatenate(ey)

    # Square-size sanity: triangulated board corner spacing vs nominal
    spacing = []
    for r in allrecs:
        if r["key"] not in used:
            continue
        ul = cv2.undistortPoints(r["left"], m["KL"], m["DL"], R=R1, P=P1).reshape(-1, 2)
        ur = cv2.undistortPoints(r["right"], m["KR"], m["DR"], R=R2, P=P2).reshape(-1, 2)
        X = cv2.triangulatePoints(P1, P2, ul.T, ur.T)
        X = (X[:3] / X[3]).T.reshape(BOARD[1], BOARD[0], 3)
        spacing.append(np.linalg.norm(X[:, -1] - X[:, 0], axis=1).mean() / (BOARD[0] - 1))

    report = (
        f"Distortion model: {best}\n"
        f"Pairs detected / used: {len(recs)} / {len(final)}\n"
        f"Image size: {size}\n"
        f"Mono RMS (L/R): {m['mono'][0]:.4f} / {m['mono'][1]:.4f} px\n"
        f"Stereo RMS (joint refinement): {m['rms']:.4f} px\n"
        f"Rig prediction error on used pairs: median {np.median(errs[[r['key'] in used for r in allrecs]]):.3f} px\n"
        f"Rectified epipolar |dy|: RMS {np.sqrt(np.mean(ey**2)):.3f} px, 95% {np.percentile(np.abs(ey), 95):.3f} px\n"
        f"Triangulated square size: {np.mean(spacing):.3f} +- {np.std(spacing):.3f} mm (nominal {SQUARE_MM})\n"
        f"Baseline: {np.linalg.norm(m['T']):.3f} mm ({np.linalg.norm(m['T'])/25.4:.3f} in)\n"
        f"Rectified focal length: {P1[0,0]:.2f} px\n"
        f"Depth resolution per 0.25 px disparity @1.5 m: {0.25*1500**2/(P1[0,0]*np.linalg.norm(m['T'])):.2f} mm, "
        f"@3 m: {0.25*3000**2/(P1[0,0]*np.linalg.norm(m['T'])):.2f} mm\n"
        f"KL=\n{m['KL']}\nDL={m['DL'].ravel()}\nKR=\n{m['KR']}\nDR={m['DR'].ravel()}\n"
        f"R=\n{m['R']}\nT={m['T'].ravel()}\n"
        f"Held-out scores per model: { {k: round(v[0], 4) for k, v in results.items()} }\n")
    (OUT / "calibration_report.txt").write_text(report)
    print("\n" + report)

    # rectified preview of a data pair
    from common import data_pairs, StereoRig
    rig = StereoRig(OUT / "stereo_calibration.npz")
    p = data_pairs("model", verbose=False)[10]
    l, r = rig.rectify(read_image(p.left), read_image(p.right))
    prev = np.hstack([l, r])
    for y in range(0, prev.shape[0], 40):
        cv2.line(prev, (0, y), (prev.shape[1], y), (0, 255, 0), 1)
    cv2.imwrite(str(OUT / "rectified_preview_model.jpg"), cv2.resize(prev, None, fx=0.5, fy=0.5))


if __name__ == "__main__":
    main()
