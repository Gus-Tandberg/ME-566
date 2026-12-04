"""ME 566 Homework 3, Part 4: warp one image onto the Part 3 canvas.
Run directly in an IDE. Requires OpenCV and NumPy.
"""
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / 'turbine_blade'
GEOMETRY_FILE = ROOT / 'results' / 'part3' / 'canvas_geometry.npz'
OUTPUT_DIR = ROOT / 'results' / 'part4'
IMAGE_NUMBER = 7  # one-based image number; change to select another image
PREVIEW_MAX_HEIGHT = 1800


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise IOError(f'Could not save {path}')


def main():
    with np.load(GEOMETRY_FILE, allow_pickle=False) as d:
        names = d['filenames']
        i = IMAGE_NUMBER - 1
        if not 0 <= i < len(names):
            raise ValueError('IMAGE_NUMBER is outside the image sequence.')
        if not d['valid'][i]:
            raise ValueError('Selected image was not registered in Part 2.')
        name = str(names[i])
        H = d['H_to_canvas'][i].astype(np.float64)
        width, height = map(int, d['canvas_size'])
        w, h = map(int, d['image_sizes'][i])
        calibration = str(d['calibration_file'])
    if not (0 < width < 32767 and 0 < height < 32767 and 0 < w < 32767 and 0 < h < 32767):
        raise ValueError('Image or canvas exceeds the supported size for this implementation.')
    image = cv2.imread(str(IMAGE_DIR / name), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(IMAGE_DIR / name)
    if image.shape[:2] != (h, w):
        raise ValueError('Image dimensions differ from the Part 2 dimensions.')
    if calibration:
        p = Path(calibration)
        if not p.is_absolute():
            p = ROOT / p
        with np.load(p, allow_pickle=False) as c:
            K = c['camera_matrix']
            D = c['distortion_coefficients'] if 'distortion_coefficients' in c else c['dist_coeffs']
        image = cv2.undistort(image, K, D)

    # Use outer image edges, consistent with Part 3.
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    q = np.column_stack((corners, np.ones(4))) @ H.T
    den = q[:, 2]
    if not np.isfinite(q).all() or np.any(np.abs(den) < 1e-10) or den.min()*den.max() <= 0:
        raise ValueError('Invalid or unbounded transformed footprint.')
    xy = q[:, :2] / den[:, None]
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    contained = bool(np.all(lo >= -1e-6) and np.all(hi <= np.array([width, height])+1e-6))
    if not contained:
        raise ValueError(f'Image extends outside canvas: {xy}')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f'image_{IMAGE_NUMBER:03d}'
    print(f'Warping {name} to {width:,} x {height:,} pixels', flush=True)
    # The destination is a blank black canvas; the source-to-canvas H includes translation.
    warped = cv2.warpPerspective(image, H, (width, height), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    save(OUTPUT_DIR / f'{tag}_warped.png', warped)
    # A compact report graphic: no extra full-resolution canvas allocation.
    scale = min(1., PREVIEW_MAX_HEIGHT/height, 1800/width)
    pw, ph = max(1, round(width*scale)), max(1, round(height*scale))
    preview = cv2.resize(warped, (pw, ph), interpolation=cv2.INTER_AREA)
    del warped
    # Display boundaries in preview coordinates, padded to show canvas edges.
    pad = 32
    preview = cv2.copyMakeBorder(preview, 65, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255,255,255))
    pts = np.rint(xy * [pw/width, ph/height] + [pad,65]).astype(np.int32)
    cv2.rectangle(preview, (pad,65), (pad+pw,65+ph), (100,100,100), 1)
    cv2.polylines(preview, [pts], True, (0,200,0), 2, cv2.LINE_AA)
    cv2.putText(preview, f'Image {IMAGE_NUMBER}: warped onto canvas', (12,25), cv2.FONT_HERSHEY_SIMPLEX, .55, (0,0,0), 1, cv2.LINE_AA)
    cv2.putText(preview, f'{width:,} x {height:,} px | Contained: YES', (12,48), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,0,0), 1, cv2.LINE_AA)
    save(OUTPUT_DIR / f'{tag}_preview.png', preview)
    report = (f'Image {IMAGE_NUMBER}: {name}\nSource: {w} x {h} pixels\n'
              f'Canvas: {width} x {height} pixels\nCanvas homography:\n{H}\n'
              f'Transformed corners (TL, TR, BR, BL):\n{xy}\n'
              f'Footprint minimum (x,y): {lo}\nFootprint maximum (x,y): {hi}\n'
              f'Entire geometric footprint contained: {contained}\n')
    (OUTPUT_DIR / f'{tag}_warp_report.txt').write_text(report, encoding='utf-8')
    print(report)
    print(f'Saved to {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
