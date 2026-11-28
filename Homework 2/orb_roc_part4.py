"""ME 566 Homework 2, Problem 4: ROC analysis of ORB descriptor matches.

Uses the CSV exported by the Harris + ANMS Problem 3 program:
    part3_results/nearest_pair_data_for_part4_roc.csv

Run this script from any working directory; it resolves paths relative to itself.
Requires: numpy, pandas, matplotlib.

Important: 'actual_correct' is derived from a single estimated homography
and 3-pixel reprojection tolerance, NOT independent correspondence ground truth.
With camera translation and multiple scene depths, parallax can cause true
physical correspondences to be labeled incorrect. The ROC evaluates the
nearest-neighbor candidates only, not all possible keypoint pairs.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
from camera_calibration_utils import calibration_fingerprint

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / 'part3_results' / 'nearest_pair_data_for_part4_roc.csv'
OUTPUT = ROOT / 'part4_results'
DESCRIPTOR = 'ORB'
DEFAULT_THRESHOLD = 0.75


def rates_at_threshold(labels, ratios, threshold):
    """A smaller nearest/second-nearest descriptor ratio is more confident."""
    accepted = ratios < threshold
    positive = labels == 1
    negative = ~positive
    tp = int(np.sum(accepted & positive))
    fp = int(np.sum(accepted & negative))
    fn = int(np.sum(~accepted & positive))
    tn = int(np.sum(~accepted & negative))
    tpr = tp / (tp + fn) if tp + fn else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    precision = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
    return dict(threshold=threshold, TP=tp, FP=fp, FN=fn, TN=tn,
                TPR=tpr, FPR=fpr, precision=precision, F1=f1)


def calculate_roc(df):
    labels = df['actual_correct'].to_numpy(dtype=int)
    ratios = df['ratio'].to_numpy(dtype=float)
    valid = np.isfinite(ratios) & np.isin(labels, [0, 1])
    labels, ratios = labels[valid], ratios[valid]
    if len(labels) == 0:
        raise ValueError('No valid labeled candidate matches found.')
    if len(np.unique(labels)) < 2:
        raise ValueError('ROC requires both correct and incorrect labeled candidates.')

    # Strict inequality: thresholds just above each unique observed ratio
    # accept that ratio; -inf and +inf include the ROC endpoints.
    thresholds = np.concatenate(([-np.inf], np.nextafter(np.unique(ratios), np.inf), [np.inf]))
    rows = [rates_at_threshold(labels, ratios, t) for t in thresholds]
    curve = pd.DataFrame(rows)
    curve = curve.sort_values(['FPR', 'TPR']).reset_index(drop=True)
    auc = float(np.trapezoid(curve['TPR'].to_numpy(), curve['FPR'].to_numpy()))
    default = rates_at_threshold(labels, ratios, DEFAULT_THRESHOLD)
    return curve, auc, default, len(labels)


def plot_roc(curve, auc, default, title, path):
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    ax.plot(curve.FPR, curve.TPR, linewidth=2.2, label=f'ORB ROC (AUC = {auc:.3f})')
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Random classifier (AUC = 0.5)')
    ax.scatter([default['FPR']], [default['TPR']], s=85, zorder=5,
               label=f"Ratio threshold {DEFAULT_THRESHOLD:.2f}: "
                     f"FPR={default['FPR']:.3f}, TPR={default['TPR']:.3f}")
    ax.set(xlabel='False Positive Rate (FP / (FP + TN))',
           ylabel='True Positive Rate (TP / (TP + FN))', title=title,
           xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    ax.grid(alpha=0.3)
    ax.legend(loc='lower right', fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    if not INPUT.exists():
        raise FileNotFoundError(
            f'Missing {INPUT}\nRun the Problem 3 Harris + ANMS descriptor program first. '
            'It must generate nearest_pair_data_for_part4_roc.csv.')
    marker = INPUT.parent / "roc_data_calibration.json"
    if not marker.is_file():
        raise RuntimeError("Part 3 CSV is not verified as calibrated. Run the updated Part 3 program first.")
    metadata = json.loads(marker.read_text())
    if not metadata.get("images_undistorted") or metadata.get("calibration_sha256") != calibration_fingerprint():
        raise RuntimeError("Part 3 ROC data uses a different calibration file. Rerun updated Part 3.")
    print("Using ORB match data generated from undistorted images")
    df = pd.read_csv(INPUT)
    needed = {'descriptor', 'image', 'ratio', 'actual_correct'}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f'Input CSV is missing required columns: {sorted(missing)}')
    df = df[df.descriptor.astype(str).str.upper() == DESCRIPTOR].copy()
    if df.empty:
        raise ValueError('No ORB records in the Part 3 CSV.')
    OUTPUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, subset in [('ALL_TRANSFORMS', df), *list(df.groupby('image', sort=False))]:
        try:
            curve, auc, default, count = calculate_roc(subset)
        except ValueError as exc:
            print(f'Skipping {name}: {exc}')
            continue
        stem = str(name).lower()
        curve.to_csv(OUTPUT / f'orb_roc_points_{stem}.csv', index=False)
        plot_roc(curve, auc, default,
                 f'ORB ROC — {name.replace("_", " ").title()} (n={count})',
                 OUTPUT / f'orb_roc_{stem}.png')
        rows.append(dict(image=name, candidates=count, positives=int((subset.actual_correct == 1).sum()),
                         negatives=int((subset.actual_correct == 0).sum()),
                         AUC=auc, **default))
        print(f'{name:17} AUC={auc:.3f} TPR@0.75={default["TPR"]:.3f} '
              f'FPR@0.75={default["FPR"]:.3f} (n={count})')

    if not rows:
        raise RuntimeError('Could not construct an ROC curve: check geometric labels.')
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT / 'orb_roc_summary.csv', index=False)

    # Overlay all per-transformation curves for visual comparison.
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for row in rows:
        if row['image'] == 'ALL_TRANSFORMS':
            continue
        points = pd.read_csv(OUTPUT / f"orb_roc_points_{row['image'].lower()}.csv")
        ax.plot(points.FPR, points.TPR, label=f"{row['image']} (AUC {row['AUC']:.3f})")
    ax.plot([0, 1], [0, 1], '--', color='gray', label='Random')
    ax.set(xlabel='False Positive Rate', ylabel='True Positive Rate',
           title='ORB ROC by camera transformation', xlim=(0, 1), ylim=(0, 1))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT / 'orb_roc_all_transformations.png', dpi=220)
    plt.close(fig)
    print(f'\nSaved ROC graphics and CSVs to {OUTPUT}')
    print('CAUTION: Labels use a single homography and may be wrong under parallax.')


if __name__ == '__main__':
    main()
