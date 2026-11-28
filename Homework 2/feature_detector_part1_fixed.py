"""ME 566 Part 1: detector timing, counts, repeatability, and visual comparisons.
Install: pip install opencv-python numpy pandas matplotlib
Put seven named photographs in the images folder alongside this script.
"""
from pathlib import Path
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from camera_calibration_utils import undistort, calibration_fingerprint

ROOT = Path(__file__).resolve().parent
INPUT_DIR = ROOT / 'images'
OUTPUT_DIR = ROOT / 'part1_results'
NAMES = ['baseline','zoom1','zoom2','translation1','translation2','tilt1','tilt2']
METHODS = ['DoG','Harris','Shi-Tomasi','FAST']
EXTENSIONS = ('.png','.jpg','.jpeg','.bmp','.tif','.tiff')
N_RUNS = 5
MAX_FEATURES = 1500
MATCH_TOLERANCE_PX = 3.0
PANEL_WIDTH, PANEL_HEIGHT, HEADER_HEIGHT = 480, 360, 42


def load_image(name):
    found = [INPUT_DIR / (name + ext) for ext in EXTENSIONS if (INPUT_DIR / (name + ext)).is_file()]
    if len(found) != 1:
        raise FileNotFoundError(f'Expected one image named {name} in {INPUT_DIR}; found: {[p.name for p in INPUT_DIR.glob("*")]}')
    image = cv2.imread(str(found[0]), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f'Cannot read {found[0]}')
    return undistort(image)


def detect(method, gray):
    if method == 'DoG':
        return cv2.SIFT_create(nfeatures=0).detect(gray, None)
    if method in ('Harris', 'Shi-Tomasi'):
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=10000, qualityLevel=0.005,
                                      minDistance=3, useHarrisDetector=(method == 'Harris'), k=0.04)
        return [] if pts is None else [cv2.KeyPoint(float(p[0][0]), float(p[0][1]), 3) for p in pts]
    if method == 'FAST':
        return cv2.FastFeatureDetector_create(threshold=15, nonmaxSuppression=True).detect(gray, None)
    raise ValueError(method)


def select_features(kp):
    return sorted(kp, key=lambda k: k.response, reverse=True)[:MAX_FEATURES]


def estimate_homography(base, target):
    sift = cv2.SIFT_create(nfeatures=6000)
    a, da = sift.detectAndCompute(base, None)
    b, db = sift.detectAndCompute(target, None)
    if da is None or db is None or len(db) < 2:
        return None, 0
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < 0.7*n.distance]
    if len(good) < 8:
        return None, len(good)
    src = np.float32([a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    return H, int(mask.sum()) if mask is not None else 0


def points_from_keypoints(kp):
    return np.float32([k.pt for k in kp]).reshape(-1, 2)


def match_geometry(base_kp, target_kp, H, target_shape):
    """Return eligible/matched masks and the same percentage used for CSV and panels."""
    base = points_from_keypoints(base_kp)
    other = points_from_keypoints(target_kp)
    eligible = np.zeros(len(base), dtype=bool)
    matched_base = np.zeros(len(base), dtype=bool)
    matched_target = np.zeros(len(other), dtype=bool)
    if H is None or len(base) == 0:
        return np.nan, 0, 0, eligible, matched_base, matched_target
    projected = cv2.perspectiveTransform(base.reshape(-1, 1, 2), H).reshape(-1, 2)
    h, w = target_shape[:2]
    eligible = (np.isfinite(projected).all(axis=1) & (projected[:, 0] >= 0) &
                (projected[:, 0] < w) & (projected[:, 1] >= 0) & (projected[:, 1] < h))
    indices = np.flatnonzero(eligible)
    if len(indices) == 0:
        return np.nan, 0, 0, eligible, matched_base, matched_target
    if len(other):
        cell = MATCH_TOLERANCE_PX
        grid = {}
        for j, (x, y) in enumerate(other):
            grid.setdefault((int(x // cell), int(y // cell)), []).append(j)
        edges = []
        for i in indices:
            x, y = projected[i]
            cx, cy = int(x // cell), int(y // cell)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in grid.get((cx + dx, cy + dy), []):
                        d2 = float(np.sum((projected[i] - other[j])**2))
                        if d2 <= cell**2:
                            edges.append((d2, int(i), j))
        for _, i, j in sorted(edges):
            if not matched_base[i] and not matched_target[j]:
                matched_base[i] = True
                matched_target[j] = True
    count = int(matched_base.sum())
    return 100*count/len(indices), count, len(indices), eligible, matched_base, matched_target


def panel(image, label):
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    # Keep the original aspect ratio instead of stretching photographs.
    h, w = image.shape[:2]
    scale = min(PANEL_WIDTH/w, PANEL_HEIGHT/h)
    resized = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))))
    canvas = np.zeros((PANEL_HEIGHT, PANEL_WIDTH, 3), dtype=np.uint8)
    y, x = (PANEL_HEIGHT-resized.shape[0])//2, (PANEL_WIDTH-resized.shape[1])//2
    canvas[y:y+resized.shape[0], x:x+resized.shape[1]] = resized
    header = np.zeros((HEADER_HEIGHT, PANEL_WIDTH, 3), dtype=np.uint8)
    cv2.putText(header, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .60,
                (255,255,255), 2, cv2.LINE_AA)
    return np.vstack((header, canvas))


def draw_points(gray, points, color, radius=3):
    result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray.copy()
    h, w = result.shape[:2]
    for x, y in points:
        if np.isfinite(x) and np.isfinite(y) and 0 <= x < w and 0 <= y < h:
            cv2.circle(result, (round(float(x)), round(float(y))), radius, color, -1, cv2.LINE_AA)
    return result


def save_detector_comparisons(images, geometry, selected_by_method):
    outdir = OUTPUT_DIR / 'detector_comparisons'
    outdir.mkdir(parents=True, exist_ok=True)
    base_img = images['baseline']
    bh, bw = base_img.shape[:2]
    for method in METHODS:
        rows = []
        base_kp = selected_by_method[method]['baseline']
        base_pts = points_from_keypoints(base_kp)
        for name in NAMES:
            target_img = images[name]
            target_kp = selected_by_method[method][name]
            target_pts = points_from_keypoints(target_kp)
            left = panel(draw_points(target_img, target_pts, (0,255,255)),
                         f'{name} | {len(target_pts)} selected')
            if name == 'baseline':
                reference = draw_points(base_img, base_pts, (0,255,255))
                middle = panel(reference, 'Baseline reference')
                right = panel(reference, 'Baseline (no warp)')
            elif geometry[name][0] is None:
                blank = np.zeros_like(base_img)
                middle = panel(blank, f'{name} | Homography unavailable')
                right = panel(blank, f'{name} | Cannot warp')
            else:
                H = geometry[name][0]
                rep, matches, eligible_count, eligible, matched_base, matched_target = match_geometry(
                    base_kp, target_kp, H, target_img.shape)
                H_inv = np.linalg.inv(H)
                warped_points = cv2.perspectiveTransform(target_pts.reshape(-1,1,2), H_inv).reshape(-1,2) if len(target_pts) else target_pts
                # Red: eligible baseline points not repeated. Gray: outside target field of view.
                view = draw_points(base_img, base_pts[~eligible], (140,140,140), 2)
                view = draw_points(view, base_pts[eligible & ~matched_base], (0,0,255), 3)
                view = draw_points(view, warped_points[~matched_target], (255,0,0), 2)
                view = draw_points(view, base_pts[matched_base], (0,255,0), 3)
                middle = panel(view, f'{name} | {rep:.1f}% ({matches}/{eligible_count})')
                warped = cv2.warpPerspective(target_img, H_inv, (bw,bh))
                right = panel(draw_points(warped, warped_points, (0,255,255)), f'{name} | Warped detections')
            rows.append(np.hstack((left, middle, right)))
        output = outdir / f'{method.lower().replace("-", "_")}_comparison.png'
        cv2.imwrite(str(output), np.vstack(rows))
        print('Saved:', output)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    images = {name: load_image(name) for name in NAMES}
    print("Calibration SHA-256:", calibration_fingerprint())
    geometry = {'baseline': (np.eye(3), -1)}
    for name in NAMES[1:]:
        geometry[name] = estimate_homography(images['baseline'], images[name])
        H, inliers = geometry[name]
        if H is None:
            print(f'WARNING: homography failed for {name}')
        else:
            np.save(OUTPUT_DIR / f'homography_baseline_to_{name}.npy', H)
            print(f'{name}: {inliers} RANSAC inliers')
    pd.DataFrame([{'image': name, 'homography_inliers': geometry[name][1],
                   'homography_success': geometry[name][0] is not None}
                  for name in NAMES]).to_csv(OUTPUT_DIR/'geometry_quality.csv', index=False)

    selected_by_method = {method: {} for method in METHODS}
    records = []
    for method in METHODS:
        # One baseline reference, excluded from timing.
        baseline_kp = select_features(detect(method, images['baseline']))
        for name in NAMES:
            gray = images[name]
            for run in range(1, N_RUNS+1):
                start = time.perf_counter_ns()
                all_kp = detect(method, gray)
                elapsed_ms = (time.perf_counter_ns()-start)/1e6
                selected = select_features(all_kp)
                if run == 1:
                    selected_by_method[method][name] = selected
                if name == 'baseline':
                    rep, matches, eligible = np.nan, 0, 0
                else:
                    rep, matches, eligible, _, _, _ = match_geometry(
                        baseline_kp, selected, geometry[name][0], gray.shape)
                records.append({'detector':method,'image':name,'run':run,
                                'time_ms':elapsed_ms,'feature_count':len(all_kp),
                                'selected_count':len(selected),'repeatability_pct':rep,
                                'repeated_points':matches,'eligible_reference_points':eligible})
                print(f'{method:11s} {name:14s} run {run}: {elapsed_ms:.2f} ms, '
                      f'{len(all_kp)} features, repeatability={rep:.1f}%')
            preview = cv2.drawKeypoints(gray, selected_by_method[method][name], None,
                                        color=(0,255,0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
            cv2.imwrite(str(OUTPUT_DIR/f'keypoints_{method}_{name}.png'), preview)
    raw = pd.DataFrame(records)
    raw.to_csv(OUTPUT_DIR/'individual_runs.csv', index=False)
    summary = raw.groupby(['detector','image'], sort=False).agg(
        time_mean_ms=('time_ms','mean'), time_std_ms=('time_ms','std'),
        features_mean=('feature_count','mean'), features_std=('feature_count','std'),
        repeatability_mean_pct=('repeatability_pct','mean'),
        repeatability_std_pct=('repeatability_pct','std')).reset_index()
    summary.to_csv(OUTPUT_DIR/'summary.csv', index=False)
    for metric, ylabel, filename in [
        ('time_mean_ms','Detection time (ms)','speed.png'),
        ('features_mean','Detected features (raw)','feature_counts.png'),
        ('repeatability_mean_pct','Repeatability (%)','repeatability.png')]:
        fig, ax = plt.subplots(figsize=(11,5.5))
        subset = summary.set_index(['detector','image'])
        for method in METHODS:
            ax.plot(range(len(NAMES)), [subset.loc[(method,name),metric] for name in NAMES],
                    marker='o', label=method)
        ax.set_xticks(range(len(NAMES)), NAMES, rotation=25, ha='right')
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel+' by detector and camera position')
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR/filename, dpi=200)
        plt.close(fig)
    save_detector_comparisons(images, geometry, selected_by_method)
    print(f'\nSaved results to: {OUTPUT_DIR}')

if __name__ == '__main__':
    main()
