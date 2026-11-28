"""ME 566 Homework 2 - Part 3: SIFT vs BRIEF vs ORB descriptors.

Uses the SAME Harris + spatial ANMS keypoints for all three descriptors.
Requires files alongside this script:
  feature_detector_part1_fixed.py
  feature_selection_part2_anms.py
  images/baseline.*, zoom1.*, zoom2.*, translation1.*, translation2.*, tilt1.*, tilt2.*

Install:
  python -m pip install opencv-contrib-python numpy pandas matplotlib
Run:
  python feature_descriptors_part3_harris.py

IMPORTANT: The geometric labels are approximate, based on SIFT/RANSAC homographies
estimated by the Part 1 code, not manually measured independent ground truth.
Each evaluated pair is the nearest-descriptor neighbor for one reference keypoint.
The 2x2 confusion matrix compares whether that pair passes Lowe's ratio test
(predicted match) with whether it agrees with the homography (geometrically correct).
Unmatched query keypoints and other potential pairs are outside this matrix.
"""
from pathlib import Path
import importlib.util
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
from camera_calibration_utils import calibration_fingerprint

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "part3_results"
PART1_FILE = ROOT / "feature_detector_part1_fixed.py"
PART2_FILE = ROOT / "feature_selection_part2_anms.py"
NAMES = ["baseline", "zoom1", "zoom2", "translation1", "translation2", "tilt1", "tilt2"]
DESCRIPTORS = ("SIFT", "BRIEF", "ORB")
MAX_FEATURES = 500
ROBUSTNESS = 0.90
MATCH_TOLERANCE_PX = 3.0
RATIO_THRESHOLD = 0.75
BRIEF_BYTES = 32
# Fixed Harris keypoint patch size and gradient orientation across all methods.
KEYPOINT_SIZE = 31.0
ORIENTATION_RADIUS = 15


def load_module(filename, name):
    spec = importlib.util.spec_from_file_location(name, filename)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Missing {filename}. Keep all three scripts in one folder.")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


part1 = load_module(PART1_FILE, "hw2_part1")
part2 = load_module(PART2_FILE, "hw2_part2")


def assign_orientation(gray, keypoints):
    """Assign a gradient-histogram orientation to Harris keypoints.

    All three descriptor methods receive identical position, size, and angle.
    BRIEF intentionally uses no rotation steering; SIFT and ORB use the angle.
    """
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    h, w = gray.shape
    result = []
    for k in keypoints:
        x, y = (int(round(v)) for v in k.pt)
        r = ORIENTATION_RADIUS
        if x-r < 0 or y-r < 0 or x+r >= w or y+r >= h:
            continue
        dx = gx[y-r:y+r+1, x-r:x+r+1]
        dy = gy[y-r:y+r+1, x-r:x+r+1]
        mag, theta = cv2.cartToPolar(dx, dy, angleInDegrees=True)
        # Dominant orientation from a 36-bin weighted histogram.
        yy, xx = np.mgrid[-r:r+1, -r:r+1]
        weight = np.exp(-(xx*xx + yy*yy) / (2 * (r / 2.0)**2))
        bins = np.floor(theta / 10).astype(np.int32) % 36
        hist = np.bincount(bins.ravel(), weights=(mag*weight).ravel(), minlength=36)
        angle = float(np.argmax(hist) * 10.0 + 5.0)
        result.append(cv2.KeyPoint(float(k.pt[0]), float(k.pt[1]), KEYPOINT_SIZE,
                                   angle, float(k.response), int(k.octave), int(k.class_id)))
    return result


def detector_and_selector(images):
    selected = {}
    for name, gray in images.items():
        candidates = part2.detect_with_scores("Harris", gray)
        picked, _ = part2.anms(candidates, n=MAX_FEATURES, robustness=ROBUSTNESS)
        oriented = assign_orientation(gray, picked)
        selected[name] = oriented
        print(f"Harris + ANMS: {name:14} candidates={len(candidates):5} "
              f"selected={len(picked):4} usable={len(oriented):4}")
    return selected


def make_descriptor(method):
    if method == "SIFT":
        return cv2.SIFT_create()
    if method == "ORB":
        return cv2.ORB_create(nfeatures=MAX_FEATURES, edgeThreshold=16,
                              patchSize=31, fastThreshold=20)
    if method == "BRIEF":
        if not hasattr(cv2, "xfeatures2d") or not hasattr(cv2.xfeatures2d, "BriefDescriptorExtractor_create"):
            raise RuntimeError("BRIEF requires opencv-contrib-python. "
                               "Install with: python -m pip uninstall -y opencv-python opencv-contrib-python; "
                               "python -m pip install opencv-contrib-python")
        return cv2.xfeatures2d.BriefDescriptorExtractor_create(bytes=BRIEF_BYTES,
                                                               use_orientation=False)
    raise ValueError(method)


def compute_descriptors(method, images, selected):
    extractor = make_descriptor(method)
    outputs = {}
    for name in NAMES:
        t0 = time.perf_counter()
        kp, descriptors = extractor.compute(images[name], list(selected[name]))
        ms = (time.perf_counter() - t0) * 1000.0
        kp = list(kp or [])
        outputs[name] = (kp, descriptors, ms)
        print(f"  {method:5} {name:14} descriptors={len(kp):4} time={ms:7.2f} ms")
    return outputs


def homography_for(name, images):
    """Re-estimate from the UNDISTORTED images; never reuse raw-image homographies."""
    H, _ = part1.estimate_homography(images["baseline"], images[name])
    return H


def evaluate_pair(method, base, target, H, target_shape):
    """Return per-query nearest-neighbor pair labels and predictions.

    Ground-truth label: nearest descriptor candidate is within 3px of the
    baseline point projected into target image by H.
    Prediction: nearest descriptor candidate passes Lowe's ratio test.
    This is a pair-classification confusion matrix, NOT a complete
    correspondence-recall confusion matrix over all possible feature pairs.
    """
    bkp, bdesc, _ = base
    tkp, tdesc, _ = target
    if H is None or bdesc is None or tdesc is None or len(tkp) < 2:
        return None
    norm = cv2.NORM_L2 if method == "SIFT" else cv2.NORM_HAMMING
    matcher = cv2.BFMatcher(normType=norm, crossCheck=False)
    knn = matcher.knnMatch(bdesc, tdesc, k=2)
    coords = np.float32([k.pt for k in bkp]).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(coords, H).reshape(-1, 2)
    h, w = target_shape
    inside = np.isfinite(projected).all(axis=1)
    inside &= (projected[:, 0] >= 0) & (projected[:, 0] < w)
    inside &= (projected[:, 1] >= 0) & (projected[:, 1] < h)
    records = []
    for qi, neighbors in enumerate(knn):
        if not inside[qi] or len(neighbors) != 2:
            continue
        m, n = neighbors
        tx, ty = tkp[m.trainIdx].pt
        error = float(np.linalg.norm(projected[qi] - [tx, ty]))
        ratio = float(m.distance / n.distance) if n.distance > 0 else (
            0.0 if m.distance == 0 else 1.0)
        records.append(dict(query_index=qi, train_index=m.trainIdx,
                            nearest_distance=float(m.distance),
                            second_distance=float(n.distance),
                            ratio=ratio, geometric_error_px=error,
                            actual_correct=int(error <= MATCH_TOLERANCE_PX),
                            accepted=int(ratio < RATIO_THRESHOLD)))
    return pd.DataFrame(records)


def scores(frame):
    if frame is None or frame.empty:
        return dict(TP=0, FP=0, FN=0, TN=0, precision=np.nan,
                    recall=np.nan, accuracy=np.nan, f1=np.nan)
    truth = frame.actual_correct.to_numpy(dtype=bool)
    pred = frame.accepted.to_numpy(dtype=bool)
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    tn = int(np.count_nonzero(~pred & ~truth))
    def safe(a, b):
        return a/b if b else np.nan
    precision = safe(tp, tp+fp)
    recall = safe(tp, tp+fn)
    f1 = safe(2*tp, 2*tp+fp+fn)
    return dict(TP=tp, FP=fp, FN=fn, TN=tn,
                precision=precision, recall=recall,
                accuracy=safe(tp+tn, tp+tn+fp+fn), f1=f1)


def plot_confusion(method, name, result):
    cm = np.array([[result["TN"], result["FP"]], [result["FN"], result["TP"]]])
    fig, ax = plt.subplots(figsize=(5.3, 4.6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Rejected", "Accepted"])
    ax.set_yticks([0, 1], ["Incorrect", "Correct"])
    ax.set_xlabel("Predicted match decision (ratio test)")
    ax.set_ylabel("Nearest-pair geometric correctness")
    ax.set_title(f"{method} - {name}")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 and cm.max() else "black",
                    fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT / f"confusion_{method.lower()}_{name}.png", dpi=180)
    plt.close(fig)



def plot_descriptor_confusion_sheet(method, results):
    """Save all six transformations plus the pooled confusion matrix in one PNG."""
    order = NAMES[1:] + ["ALL_TRANSFORMS"]
    by_name = {r["image"]: r for r in results}
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.7), constrained_layout=True)
    fig.suptitle(f"{method} descriptor — Harris + ANMS confusion matrices",
                 fontsize=17, fontweight="bold")
    for ax, name in zip(axes.flat, order):
        row = by_name.get(name)
        if row is None:
            ax.set_visible(False)
            continue
        cm = np.array([[row["TN"], row["FP"]],
                       [row["FN"], row["TP"]]], dtype=int)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(int(cm.max()), 1))
        ax.set_title(name.replace("_", " ").title(), fontsize=12,
                     fontweight="bold" if name == "ALL_TRANSFORMS" else "normal")
        ax.set_xticks([0, 1], ["Rejected", "Accepted"])
        ax.set_yticks([0, 1], ["Incorrect", "Correct"])
        ax.set_xlabel("Ratio-test decision")
        ax.set_ylabel("Geometric correctness")
        for i in range(2):
            for j in range(2):
                value = int(cm[i, j])
                ax.text(j, i, f"{value}\n{(('TN', 'FP'), ('FN', 'TP'))[i][j]}",
                        ha="center", va="center", fontsize=11,
                        color="white" if value > cm.max()/2 and cm.max() else "black")
        ax.text(.5, -.27,
                f"Precision: {row['precision']:.1%}   Recall: {row['recall']:.1%}   F1: {row['f1']:.3f}",
                transform=ax.transAxes, ha="center", fontsize=9)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(.5, .65, "Rows: geometric correctness\n"
                      "Columns: ratio-test decision\n\n"
                      "TP = correct + accepted\nFP = incorrect + accepted\n"
                      "FN = correct + rejected\nTN = incorrect + rejected",
                      ha="center", va="center", fontsize=11)
    fig.savefig(OUT / f"confusion_matrices_{method.lower()}_combined.png", dpi=180)
    plt.close(fig)

def save_match_visual(method, name, base_image, target_image, base, target, frame):
    """Draw accepted matches with explicit BGR colors.

    GREEN = accepted and geometrically correct under the estimated homography.
    RED   = accepted but inconsistent with that homography.
    These are homography-based labels, not independently verified true matches.
    """
    if frame is None or frame.empty:
        return
    bkp, _, _ = base
    tkp, _, _ = target
    accepted = frame[frame.accepted == 1]
    good = accepted[accepted.actual_correct == 1].head(70)
    bad = accepted[accepted.actual_correct == 0].head(30)

    left = cv2.cvtColor(base_image, cv2.COLOR_GRAY2BGR) if base_image.ndim == 2 else base_image.copy()
    right = cv2.cvtColor(target_image, cv2.COLOR_GRAY2BGR) if target_image.ndim == 2 else target_image.copy()
    h = max(left.shape[0], right.shape[0])
    w_left = left.shape[1]
    canvas = np.zeros((h, w_left + right.shape[1], 3), dtype=np.uint8)
    canvas[:left.shape[0], :w_left] = left
    canvas[:right.shape[0], w_left:] = right

    def draw(rows, color):
        for r in rows.itertuples(index=False):
            p1 = tuple(int(round(v)) for v in bkp[int(r.query_index)].pt)
            p2 = tuple(int(round(v)) for v in tkp[int(r.train_index)].pt)
            p2 = (p2[0] + w_left, p2[1])
            cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
            cv2.circle(canvas, p1, 3, color, 1, cv2.LINE_AA)
            cv2.circle(canvas, p2, 3, color, 1, cv2.LINE_AA)

    draw(bad, (0, 0, 255))   # BGR red
    draw(good, (0, 220, 0))  # BGR green
    cv2.imwrite(str(OUT / f"matches_{method.lower()}_{name}.png"), canvas)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    images = {name: part1.load_image(name) for name in NAMES}
    print("Calibration SHA-256:", calibration_fingerprint())
    selected = detector_and_selector(images)
    all_rows = []
    all_pair_data = []
    for method in DESCRIPTORS:
        print(f"\n{method} descriptor:")
        features = compute_descriptors(method, images, selected)
        pooled = []
        method_results = []
        for name in NAMES[1:]:
            H = homography_for(name, images)
            frame = evaluate_pair(method, features["baseline"], features[name],
                                  H, images[name].shape)
            if frame is None or frame.empty:
                print(f"  {name}: no usable geometric match evaluation")
                continue
            frame.insert(0, "image", name)
            frame.insert(0, "descriptor", method)
            all_pair_data.append(frame)
            pooled.append(frame)
            row = dict(descriptor=method, image=name, **scores(frame))
            row["baseline_descriptor_count"] = len(features["baseline"][0])
            row["target_descriptor_count"] = len(features[name][0])
            row["target_descriptor_time_ms"] = features[name][2]
            all_rows.append(row)
            method_results.append(row)
            save_match_visual(method, name, images["baseline"], images[name],
                              features["baseline"], features[name], frame)
            print(f"  {name:14} TP={row['TP']:3} FP={row['FP']:3} "
                  f"FN={row['FN']:3} TN={row['TN']:3} F1={row['f1']:.3f}")
        if pooled:
            total = pd.concat(pooled, ignore_index=True)
            pooled_result = dict(descriptor=method, image="ALL_TRANSFORMS", **scores(total))
            all_rows.append(pooled_result)
            method_results.append(pooled_result)
        plot_descriptor_confusion_sheet(method, method_results)
    if not all_rows:
        raise RuntimeError("No pairs could be evaluated; check images and homographies.")
    summary = pd.DataFrame(all_rows)
    summary.to_csv(OUT / "descriptor_summary.csv", index=False)
    if all_pair_data:
        pd.concat(all_pair_data, ignore_index=True).to_csv(
            OUT / "nearest_pair_data_for_part4_roc.csv", index=False)
        (OUT / "roc_data_calibration.json").write_text(json.dumps({
            "calibration_sha256": calibration_fingerprint(),
            "images_undistorted": True,
            "ground_truth_method": "SIFT/RANSAC homography, approximate for 3D scenes"
        }, indent=2))
    pooled = summary[summary.image == "ALL_TRANSFORMS"].set_index("descriptor")
    fig, ax = plt.subplots(figsize=(8, 5))
    metrics = ["precision", "recall", "f1"]
    x = np.arange(len(DESCRIPTORS))
    for j, metric in enumerate(metrics):
        ax.bar(x + (j-1)*.24, [pooled.loc[d, metric] for d in DESCRIPTORS],
               width=.23, label=metric.capitalize())
    ax.set_xticks(x, DESCRIPTORS)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Harris + ANMS: Descriptor comparison across six transformations")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "descriptor_comparison.png", dpi=180)
    plt.close(fig)
    print(f"\nResults saved in: {OUT}")
    print("Confusion matrices use nearest-neighbor PAIR labels; see module docstring.")


if __name__ == "__main__":
    main()
