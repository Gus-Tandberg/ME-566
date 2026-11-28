"""ME 566 Homework 2, Part 2: spatial Adaptive Non-Maximal Suppression (ANMS).

This is *adaptive* NMS for conventional images, NOT the asynchronous/event-camera
ANMS algorithm in the supplied Zhou et al. paper.

Place alongside feature_detector_part1_fixed.py and the images/ directory.
Install: pip install opencv-python numpy pandas matplotlib
Run: python feature_selection_part2_anms.py
"""
from pathlib import Path
import importlib.util
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PART1 = ROOT / "feature_detector_part1_fixed.py"
OUTPUT_DIR = ROOT / "part2_results"
NAMES = ["baseline", "zoom1", "zoom2", "translation1", "translation2", "tilt1", "tilt2"]
METHODS = ["DoG", "Harris", "Shi-Tomasi", "FAST"]  # Change to ["DoG", "Harris", "Shi-Tomasi", "FAST"] to evaluate all
TARGET_FEATURES = 500
ROBUSTNESS = 0.90  # A suppressor must have response > 0.90 * candidate response
GRID_ROWS, GRID_COLS = 8, 8
N_RUNS = 5
PANEL_W, PANEL_H, HEADER_H = 480, 360, 40

spec = importlib.util.spec_from_file_location("part1", PART1)
if spec is None or spec.loader is None:
    raise FileNotFoundError(f"Could not load {PART1}. Keep this script next to the Part 1 script.")
part1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(part1)


def detect_with_scores(method, image):
    """Reuse Part 1 detectors, supplying meaningful strengths for GFTT detectors."""
    kp = part1.detect(method, image)
    if method in ("Harris", "Shi-Tomasi") and kp:
        if method == "Harris":
            response = cv2.cornerHarris(np.float32(image), 2, 3, 0.04)
        else:
            response = cv2.cornerMinEigenVal(image, 3)
        h, w = response.shape
        for k in kp:
            x = np.clip(round(k.pt[0]), 0, w - 1)
            y = np.clip(round(k.pt[1]), 0, h - 1)
            k.response = float(response[y, x])
    return kp


def anms(keypoints, n=TARGET_FEATURES, robustness=ROBUSTNESS):
    """Spatial ANMS: rank candidates by distance to nearest sufficiently stronger point.

    A stronger point j suppresses point i if response_j > robustness * response_i.
    For the strongest point(s), use infinite radius. Retain the n largest radii.

    Uses blockwise distance computation to avoid a large NxN allocation.
    Returns selected cv2.KeyPoint objects and radii in the same order.
    """
    if not 0 < robustness < 1:
        raise ValueError("robustness must be between 0 and 1")
    count = len(keypoints)
    if count == 0:
        return [], np.empty(0, dtype=np.float64)
    if count <= n:
        return list(keypoints), np.full(count, np.inf)
    xy = np.asarray([k.pt for k in keypoints], dtype=np.float64)
    strengths = np.asarray([k.response for k in keypoints], dtype=np.float64)
    # Shift negative Harris scores if present; ANMS assumes positive response scale.
    strengths = strengths - min(0.0, float(strengths.min())) + 1e-12
    order = np.argsort(-strengths, kind="stable")
    xy, strengths = xy[order], strengths[order]
    radii2 = np.full(count, np.inf, dtype=np.float64)
    # Only points with strength > robustness * strength_i can suppress i.
    # This includes some slightly weaker points, as in the classic ANMS criterion.
    for start in range(0, count, 256):
        stop = min(start + 256, count)
        block = xy[start:stop]
        d2 = np.sum((block[:, None, :] - xy[None, :, :]) ** 2, axis=2)
        eligible = strengths[None, :] > robustness * strengths[start:stop, None]
        # Exclude self, which otherwise has zero distance.
        rows = np.arange(stop - start)
        eligible[rows, start + rows] = False
        d2[~eligible] = np.inf
        radii2[start:stop] = d2.min(axis=1)
    # Prefer higher strength for ties, and retain exactly n.
    chosen_sorted = np.lexsort((-strengths, -radii2))[:n]
    chosen = order[chosen_sorted]
    return [keypoints[i] for i in chosen], np.sqrt(radii2[chosen])


def grid_coverage(keypoints, shape):
    h, w = shape[:2]
    occupied = set()
    for kp in keypoints:
        x, y = kp.pt
        c = min(GRID_COLS - 1, max(0, int(x * GRID_COLS / w)))
        r = min(GRID_ROWS - 1, max(0, int(y * GRID_ROWS / h)))
        occupied.add((r, c))
    return 100.0 * len(occupied) / (GRID_ROWS * GRID_COLS)


def draw(image, keypoints, color=(0, 255, 255)):
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for kp in keypoints:
        x, y = kp.pt
        cv2.circle(out, (round(x), round(y)), 2, color, -1, cv2.LINE_AA)
    return out


def panel(image, title):
    h, w = image.shape[:2]
    s = min(PANEL_W / w, PANEL_H / h)
    resized = cv2.resize(image, (max(1, round(w * s)), max(1, round(h * s))))
    canvas = np.zeros((PANEL_H + HEADER_H, PANEL_W, 3), dtype=np.uint8)
    x, y = (PANEL_W - resized.shape[1]) // 2, (PANEL_H - resized.shape[0]) // 2
    canvas[HEADER_H + y:HEADER_H + y + resized.shape[0], x:x + resized.shape[1]] = resized
    cv2.putText(canvas, title, (10, 27), cv2.FONT_HERSHEY_SIMPLEX,
                0.57, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas



def save_repeatability_visualization(base_img, target_img, base_kp, target_kp,
                                     H, label, image_name, output_path):
    """Part 1-style visualization: baseline detections, repeatability, warped target."""
    base_pts = part1.points_from_keypoints(base_kp)
    target_pts = part1.points_from_keypoints(target_kp)
    left = panel(draw(base_img, base_kp), f"Baseline | {len(base_kp)} selected")
    if H is None:
        blank = np.zeros_like(base_img)
        middle = panel(cv2.cvtColor(blank, cv2.COLOR_GRAY2BGR), "Homography unavailable")
        right = panel(cv2.cvtColor(blank, cv2.COLOR_GRAY2BGR), "Cannot warp")
    else:
        rep, matches, eligible_count, eligible, matched_base, matched_target = (
            part1.match_geometry(base_kp, target_kp, H, target_img.shape)
        )
        # Identical point classification and color conventions to Part 1.
        annotated = part1.draw_points(base_img, base_pts[~eligible], (140, 140, 140), 2)
        annotated = part1.draw_points(annotated, base_pts[eligible & ~matched_base],
                                      (0, 0, 255), 3)
        annotated = part1.draw_points(annotated, base_pts[matched_base],
                                      (0, 255, 0), 3)
        middle = panel(annotated, f"{label} | {rep:.1f}% ({matches}/{eligible_count})")
        try:
            inverse = np.linalg.inv(H)
            warped = cv2.warpPerspective(target_img, inverse,
                                         (base_img.shape[1], base_img.shape[0]))
            warped_pts = (cv2.perspectiveTransform(target_pts.reshape(-1, 1, 2),
                                                   inverse).reshape(-1, 2)
                          if len(target_pts) else target_pts)
            warped = part1.draw_points(warped, warped_pts, (0, 255, 255), 2)
            right = panel(warped, f"{image_name} | warped target")
        except np.linalg.LinAlgError:
            right = panel(cv2.cvtColor(np.zeros_like(base_img), cv2.COLOR_GRAY2BGR),
                          "Non-invertible homography")
    cv2.imwrite(str(output_path), np.hstack([left, middle, right]))

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    images = {name: part1.load_image(name) for name in NAMES}
    rows = []
    repeat_rows = []
    # Calculate exactly the same geometric reference used by Part 1, once per
    # baseline/target pair. Both selection strategies share these homographies.
    geometry = {name: part1.estimate_homography(images["baseline"], images[name])
                for name in NAMES[1:]}
    viz_dir = OUTPUT_DIR / "repeatability_visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        by_image = {}
        top_by_image = {}
        composite = []
        for name in NAMES:
            img = images[name]
            all_kp = detect_with_scores(method, img)
            # Fair baseline: same number of highest-scoring keypoints without ANMS.
            top_kp = sorted(all_kp, key=lambda k: k.response, reverse=True)[:TARGET_FEATURES]
            timings = []
            selected = []
            for _ in range(N_RUNS):
                start = time.perf_counter_ns()
                selected, _ = anms(all_kp)
                timings.append((time.perf_counter_ns() - start) / 1e6)
            by_image[name] = selected
            top_by_image[name] = top_kp
            top_cov = grid_coverage(top_kp, img.shape)
            anms_cov = grid_coverage(selected, img.shape)
            rows.append(dict(detector=method, image=name, detected=len(all_kp),
                             selected=len(selected), top500_coverage_pct=top_cov,
                             anms_coverage_pct=anms_cov,
                             anms_time_mean_ms=np.mean(timings),
                             anms_time_std_ms=np.std(timings, ddof=1)))
            composite.append(np.hstack([
                panel(draw(img, all_kp), f"{name} | All: {len(all_kp)}"),
                panel(draw(img, top_kp), f"Top strength | coverage {top_cov:.1f}%"),
                panel(draw(img, selected, (0, 255, 0)), f"ANMS {len(selected)} | coverage {anms_cov:.1f}%")
            ]))
            print(f"{method:11} {name:14} {len(all_kp):5} -> {len(selected):4} "
                  f"| grid coverage {top_cov:.1f}% -> {anms_cov:.1f}%")
        cv2.imwrite(str(OUTPUT_DIR / f"{method.lower().replace('-', '_')}_selection_comparison.png"),
                    np.vstack(composite))
        # Repeatability for BOTH selections, using the same homography and
        # Part 1's geometric matching function. Each selection has its own
        # baseline and target points, but the geometric reference is identical.
        # Report the eligible baseline count because camera movement changes
        # how many baseline points remain visible in the target photograph.
        for name in NAMES[1:]:
            H, inliers = geometry[name]
            result = {"detector": method, "image": name,
                      "homography_inliers": inliers,
                      "top500_selected_baseline": len(top_by_image["baseline"]),
                      "anms_selected_baseline": len(by_image["baseline"])}
            for label, selection in (("top500", top_by_image), ("anms", by_image)):
                if H is None:
                    rep, matches, eligible = np.nan, 0, 0
                else:
                    rep, matches, eligible, *_ = part1.match_geometry(
                        selection["baseline"], selection[name], H, images[name].shape)
                result[f"{label}_repeatability_pct"] = rep
                result[f"{label}_repeated_points"] = matches
                result[f"{label}_eligible_baseline_points"] = eligible
                result[f"{label}_unmatched_eligible_points"] = eligible - matches
                save_repeatability_visualization(
                    images["baseline"], images[name], selection["baseline"],
                    selection[name], H, label, name,
                    viz_dir / f"{method.lower().replace('-', '_')}_{label}_{name}.png")
            result["anms_minus_top500_pct_points"] = (
                result["anms_repeatability_pct"] - result["top500_repeatability_pct"])
            repeat_rows.append(result)
            print(f"  {method} {name}: Top-500 {result['top500_repeatability_pct']:.1f}% "
                  f"vs ANMS {result['anms_repeatability_pct']:.1f}% "
                  f"(delta {result['anms_minus_top500_pct_points']:+.1f} percentage points)")
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "anms_results.csv", index=False)
    rep_df = pd.DataFrame(repeat_rows)
    rep_df.to_csv(OUTPUT_DIR / "repeatability_comparison.csv", index=False)
    # Long-format records make the denominator and matching counts easy to audit.
    detailed_rows = []
    for result in repeat_rows:
        for label in ("top500", "anms"):
            detailed_rows.append({
                "detector": result["detector"], "image": result["image"],
                "selection": label, "selected_baseline": result[f"{label}_selected_baseline"],
                "eligible_baseline": result[f"{label}_eligible_baseline_points"],
                "repeated": result[f"{label}_repeated_points"],
                "not_repeated": result[f"{label}_unmatched_eligible_points"],
                "repeatability_pct": result[f"{label}_repeatability_pct"],
                "homography_inliers": result["homography_inliers"],
                "tolerance_px": part1.MATCH_TOLERANCE_PX,
            })
    pd.DataFrame(detailed_rows).to_csv(OUTPUT_DIR / "repeatability_detailed.csv", index=False)
    data = df[df["image"].isin(NAMES)]
    for method in METHODS:
        sub = data[data["detector"] == method].set_index("image").reindex(NAMES)
        x = np.arange(len(NAMES))
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(x - .2, sub["top500_coverage_pct"], .4, label="Top by strength")
        ax.bar(x + .2, sub["anms_coverage_pct"], .4, label="ANMS")
        ax.set_xticks(x, NAMES, rotation=20, ha="right")
        ax.set_ylim(0, 105)
        ax.set_ylabel("Occupied cells in 8x8 grid (%)")
        ax.set_title(f"{method}: Spatial coverage (same feature budget)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"{method.lower().replace('-', '_')}_coverage.png", dpi=180)
        plt.close(fig)
    # Side-by-side repeatability for a fixed feature budget.
    for method in METHODS:
        sub = rep_df[rep_df["detector"] == method].set_index("image").reindex(NAMES[1:])
        x = np.arange(len(NAMES) - 1)
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(x - .2, sub["top500_repeatability_pct"], .4, label="Top 500 by strength")
        ax.bar(x + .2, sub["anms_repeatability_pct"], .4, label="ANMS 500")
        ax.set_xticks(x, NAMES[1:], rotation=20, ha="right")
        ax.set_ylim(0, 105)
        ax.set_ylabel("Repeatability (%)")
        ax.set_title(f"{method}: Repeatability after feature selection (500 features)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"{method.lower().replace('-', '_')}_repeatability_comparison.png", dpi=180)
        plt.close(fig)
    print(f"\nSaved results in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
