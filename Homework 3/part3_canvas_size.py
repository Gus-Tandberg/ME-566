"""ME 566 Homework 3, Part 3: panorama canvas dimensions.
Run directly in an IDE. Requires numpy and matplotlib.
Uses full-resolution homographies saved by Part 2; no image warping.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / 'results' / 'part2_fixed' / 'homographies.npz'
OUTPUT_DIR = ROOT / 'results' / 'part3'
SHOW_PLOT = True


def main():
    with np.load(INPUT_FILE, allow_pickle=False) as data:
        H = data['H_to_reference'].astype(float)
        names = data['filenames']
        sizes = data['image_sizes']  # width, height
        ref = int(data['reference_index'])
        valid = data['valid'].astype(bool)
        calibration = str(data['calibration_file'])
        routes = data['routes']
    if not valid.all():
        raise ValueError('Part 2 registration failed for: ' + ', '.join(names[~valid]))
    original, transformed = [], []
    for name, (w, h), matrix in zip(names, sizes, H):
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=float)
        p = np.column_stack((corners, np.ones(4))) @ matrix.T
        # A projective horizon crossing the image makes the footprint unbounded.
        d = p[:, 2]
        if not np.isfinite(p).all() or np.any(np.abs(d) < 1e-10) or (d.min() < 0 < d.max()):
            raise ValueError(f'Unbounded or invalid image footprint: {name}')
        original.append(corners)
        transformed.append(p[:, :2] / d[:, None])
    original, transformed = np.array(original), np.array(transformed)
    lower = np.floor(transformed.min(axis=(0, 1))).astype(np.int64)
    upper = np.ceil(transformed.max(axis=(0, 1))).astype(np.int64)
    width, height = map(int, upper - lower)
    if width <= 0 or height <= 0:
        raise ValueError('Invalid canvas dimensions')
    T = np.array([[1, 0, -lower[0]], [0, 1, -lower[1]], [0, 0, 1]], dtype=float)
    H_canvas = T @ H
    canvas_corners = transformed - lower
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / 'corner_coordinates.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image_number', 'filename', 'corner', 'original_x', 'original_y', 'reference_x', 'reference_y', 'canvas_x', 'canvas_y'])
        for i, name in enumerate(names):
            for j, label in enumerate(['top_left', 'top_right', 'bottom_right', 'bottom_left']):
                writer.writerow([i+1, name, label, *original[i,j], *transformed[i,j], *canvas_corners[i,j]])
    report = (f'Reference: Image {ref+1} ({names[ref]})\n'
              f'Images: {len(names)}\n'
              f'Reference bounds: x = [{lower[0]}, {upper[0]}], y = [{lower[1]}, {upper[1]}]\n'
              f'Canvas width: {width} px\nCanvas height: {height} px\n'
              f'Canvas area: {width*height/1e6:.3f} megapixels\n'
              f'Translation matrix:\n{T}\n')
    print(report)
    with (OUTPUT_DIR / 'canvas_dimensions.txt').open('w') as f:
        f.write(report)
        for i, matrix in enumerate(H_canvas):
            f.write(f'\nImage {i+1}: {names[i]}\nCanvas homography:\n{matrix}\n')
    np.savez(OUTPUT_DIR / 'canvas_geometry.npz', H_to_canvas=H_canvas,
             H_to_reference=H, translation_matrix=T, canvas_size=np.array([width,height]),
             bounds_min=lower, bounds_max=upper, original_corners=original,
             reference_corners=transformed, canvas_corners=canvas_corners,
             filenames=names, image_sizes=sizes, reference_index=ref,
             valid=valid, routes=routes, calibration_file=calibration)
    fig, ax = plt.subplots(figsize=(9, 11), layout='constrained')
    colors = plt.get_cmap('tab10')
    for i, points in enumerate(canvas_corners):
        color = colors(i % 10)
        ax.add_patch(Polygon(points, closed=True, facecolor=color, alpha=.10))
        ax.add_patch(Polygon(points, closed=True, fill=False, edgecolor=color,
                             linewidth=2.5 if i == ref else 1.5,
                             label=f'Image {i+1}' + (' (reference)' if i == ref else '')))
        ax.scatter(*points.T, color=color, s=12)
        ax.text(*points.mean(axis=0), str(i+1), color=color, fontsize=11, weight='bold', ha='center', va='center')
    ax.add_patch(Rectangle((0,0), width,height, fill=False, edgecolor='black',
                           linestyle='--', linewidth=2, label='Canvas boundary'))
    margin = .04 * max(width,height)
    ax.set(xlim=(-margin,width+margin), ylim=(height+margin,-margin),
           xlabel='Canvas x (pixels)', ylabel='Canvas y (pixels)',
           title=f'Panorama canvas: {width:,} × {height:,} pixels')
    ax.set_aspect('equal'); ax.grid(alpha=.2); ax.legend(loc='upper left', bbox_to_anchor=(1.01,1))
    fig.savefig(OUTPUT_DIR / 'canvas_boundaries.png', dpi=300, bbox_inches='tight')
    print(f'Results saved to {OUTPUT_DIR}')
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    main()
