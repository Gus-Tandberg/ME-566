"""ME 566 HW3 Part 5: feather-blended panorama, run in IDE.
Creates three panorama variants and a side-by-side comparison graphic.
Requires numpy and opencv-python. No OpenCV Stitcher.
"""
from pathlib import Path
import hashlib
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / 'turbine_blade'
GEOMETRY_FILE = ROOT / 'results' / 'part3' / 'canvas_geometry.npz'
OUTPUT_DIR = ROOT / 'results' / 'part5'
MASK_DIR = ROOT / 'masks'
MAKE_BLADE_ONLY = True
OUTPUT_SCALE = 1.0  # 1 = original canvas resolution; 0.5 for quick tests
FEATHER_PIXELS = 250  # source pixels; width of edge taper
TILE_HEIGHT = 256
PREVIEW_MAX = 2200
COMPARISON_HEIGHT = 1200  # height of each panel in the side-by-side comparison
COMPARISON_GAP = 30
LABEL_BAND = 90
BACKGROUND_COLOR = (245, 245, 245)
TEXT_COLOR = (20, 20, 20)
BORDER_COLOR = (80, 80, 80)


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise IOError(f'Cannot write {path}')


def project(points, H):
    q = np.c_[points, np.ones(len(points))] @ H.T
    d = q[:, 2]
    if not np.isfinite(q).all() or np.any(abs(d) < 1e-10) or d.min() * d.max() <= 0:
        raise ValueError('Invalid projected footprint')
    return q[:, :2] / d[:, None]


def corners(w, h):
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=float)


def feather(mask):
    # Zero padding makes the outer image boundary an edge as well.
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    return np.minimum(dist / FEATHER_PIXELS, 1).astype(np.float32)


def add_preview_label(image, label):
    band = np.full((LABEL_BAND, image.shape[1], 3), BACKGROUND_COLOR, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.8, min(1.3, image.shape[1] / 1200))
    thickness = max(2, int(round(scale * 2)))
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)
    x = max(15, (image.shape[1] - tw) // 2)
    y = max(th + 12, (LABEL_BAND + th) // 2 - baseline)
    cv2.putText(band, label, (x, y), font, scale, TEXT_COLOR, thickness, cv2.LINE_AA)
    return np.vstack([band, image])


def build_side_by_side(entries, output_path):
    panels = []
    labels = []
    for label, image in entries:
        h, w = image.shape[:2]
        scale = COMPARISON_HEIGHT / h
        new_w = max(1, int(round(w * scale)))
        resized = cv2.resize(image, (new_w, COMPARISON_HEIGHT), interpolation=cv2.INTER_AREA)
        bordered = cv2.copyMakeBorder(resized, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=BORDER_COLOR)
        panels.append(add_preview_label(bordered, label))
        labels.append(label)

    total_width = sum(panel.shape[1] for panel in panels) + COMPARISON_GAP * (len(panels) - 1)
    total_height = max(panel.shape[0] for panel in panels)
    canvas = np.full((total_height, total_width, 3), BACKGROUND_COLOR, dtype=np.uint8)

    x = 0
    for panel in panels:
        y = 0
        canvas[y:y + panel.shape[0], x:x + panel.shape[1]] = panel
        x += panel.shape[1] + COMPARISON_GAP

    save(output_path, canvas)
    print(f'Saved {output_path}')


def blend(records, width, height, output, blade_only=False, unblended=False):
    # Disk-backed output; only a horizontal strip is accumulated in float32.
    tmp = output.with_suffix('.tmp.npy')
    canvas = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.uint8, shape=(height, width, 3))
    try:
        prepared = []
        for im, H, box, mask in records:
            weights = feather(mask) if blade_only else None
            prepared.append((im, H, box, weights))
        for y in range(0, height, TILE_HEIGHT):
            end = min(height, y + TILE_HEIGHT)
            accum = np.zeros((end - y, width, 3), np.float32)
            total = np.zeros((end - y, width), np.float32)
            for im, H, (x0, y0, x1, y1), weights in prepared:
                a, b = max(y, y0), min(end, y1)
                if a >= b or x0 >= x1:
                    continue
                local = np.array([[1, 0, -x0], [0, 1, -a], [0, 0, 1]], float) @ H
                size = (x1 - x0, b - a)
                if unblended:
                    warped = cv2.warpPerspective(im, local, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                    valid_pixels = cv2.warpPerspective(
                        np.ones(im.shape[:2], np.uint8),
                        local,
                        size,
                        flags=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT,
                    ).astype(bool)
                    sl = (slice(a - y, b - y), slice(x0, x1))
                    accum[sl][valid_pixels] = warped[valid_pixels]
                    total[sl][valid_pixels] = 1
                    continue
                if weights is None:
                    # Analytic distance to rectangular source edges, evaluated by inverse mapping.
                    inv = np.linalg.inv(local)
                    xx = np.arange(size[0], dtype=np.float64)[None, :]
                    yy = np.arange(size[1], dtype=np.float64)[:, None]
                    den = inv[2, 0] * xx + inv[2, 1] * yy + inv[2, 2]
                    with np.errstate(divide='ignore', invalid='ignore'):
                        sx = (inv[0, 0] * xx + inv[0, 1] * yy + inv[0, 2]) / den
                        sy = (inv[1, 0] * xx + inv[1, 1] * yy + inv[1, 2]) / den
                    h, w = im.shape[:2]
                    edge = np.minimum(np.minimum(sx + 1, w - sx), np.minimum(sy + 1, h - sy))
                    weight = np.where(np.isfinite(edge), np.clip(edge / FEATHER_PIXELS, 0, 1), 0).astype(np.float32)
                else:
                    weight = cv2.warpPerspective(weights, local, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                warped = cv2.warpPerspective(im, local, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                sl = (slice(a - y, b - y), slice(x0, x1))
                accum[sl] += warped.astype(np.float32) * weight[:, :, None]
                total[sl] += weight
            np.divide(accum, total[:, :, None], out=accum, where=total[:, :, None] > 1e-8)
            canvas[y:end] = np.clip(np.rint(accum), 0, 255).astype(np.uint8)
            print(f'{output.stem}: {end / height:6.1%}', end='\r', flush=True)
        canvas.flush()
        save(output, canvas)
        scale = min(1, PREVIEW_MAX / max(width, height))
        preview = cv2.resize(canvas, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
        preview_path = output.with_name(output.stem + '_preview.png')
        save(preview_path, preview)
        print(f'\nSaved {output}')
        return output, preview_path
    finally:
        del canvas
        tmp.unlink(missing_ok=True)


def main():
    if not 0 < OUTPUT_SCALE <= 1 or FEATHER_PIXELS <= 0 or TILE_HEIGHT <= 0:
        raise ValueError('Invalid scale, feather width or tile height')
    with np.load(GEOMETRY_FILE, allow_pickle=False) as d:
        names = d['filenames']
        sizes = d['image_sizes']
        matrices = d['H_to_canvas']
        valid = d['valid']
        W, H = map(int, d['canvas_size'])
        calibration = str(d['calibration_file'])
    if len(names) < 4 or not valid.all():
        raise ValueError('Need at least four successfully registered images; rerun Parts 2 and 3.')
    width, height = int(np.ceil(W * OUTPUT_SCALE)), int(np.ceil(H * OUTPUT_SCALE))
    if max(width, height) >= 32767:
        raise ValueError('Canvas too large for this implementation; reduce OUTPUT_SCALE.')
    S = np.diag([OUTPUT_SCALE, OUTPUT_SCALE, 1.0])
    K = D = None
    mode = 'raw'
    if calibration:
        p = Path(calibration)
        p = p if p.is_absolute() else ROOT / p
        mode = 'cal_' + hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        with np.load(p, allow_pickle=False) as c:
            K = c['camera_matrix']
            D = c['distortion_coefficients'] if 'distortion_coefficients' in c else c['dist_coeffs']
    records = []
    missing = []
    for name, (w, h), matrix in zip(names, sizes, matrices):
        w, h = int(w), int(h)
        if max(w, h) >= 32767:
            raise ValueError(f'Source too large: {name}')
        im = cv2.imread(str(IMAGE_DIR / str(name)))
        if im is None or im.shape[:2] != (h, w):
            raise ValueError(f'Missing image or incorrect dimensions: {name}')
        if K is not None:
            im = cv2.undistort(im, K, D)
        M = S @ matrix
        q = project(corners(w, h), M)
        lo, hi = q.min(0), q.max(0)
        if np.any(lo < -1e-5) or np.any(hi > [width + 1e-5, height + 1e-5]):
            raise ValueError(f'Outside canvas: {name}')
        x0, y0 = np.maximum(0, np.floor(lo).astype(int) - 2)
        x1, y1 = np.minimum([width, height], np.ceil(hi).astype(int) + 2)
        mask = None
        if MAKE_BLADE_ONLY:
            mp = MASK_DIR / mode / (str(name) + '.png')
            if mp.exists():
                mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != (h, w) or not np.any(mask > 127):
                missing.append(str(name))
                mask = None
            else:
                mask = np.where(mask > 127, 255, 0).astype(np.uint8)
        records.append((im, M, (x0, y0, x1, y1), mask))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = []
    full_output, full_preview = blend(records, width, height, OUTPUT_DIR / 'panorama_full.png')
    outputs.append(('Full panorama\n(no mask, feather blended)', cv2.imread(str(full_preview))))

    blade_done = False
    if MAKE_BLADE_ONLY and not missing:
        blade_output, blade_preview = blend(records, width, height, OUTPUT_DIR / 'panorama_blade_only.png', True)
        outputs.append(('Blade-only panorama\n(masked, feather blended)', cv2.imread(str(blade_preview))))
        blade_done = True
    elif missing:
        print('Blade-only output skipped; missing masks:', ', '.join(missing))

    unblended_output, unblended_preview = blend(records, width, height, OUTPUT_DIR / 'panorama_unblended.png', unblended=True)
    outputs.append(('Unblended panorama\n(no mask, no feather blending)', cv2.imread(str(unblended_preview))))

    if len(outputs) == 3 and all(img is not None for _, img in outputs):
        build_side_by_side(outputs, OUTPUT_DIR / 'panorama_comparison_side_by_side.png')
    else:
        print('Side-by-side comparison skipped because one or more preview images were unavailable.')

    report = (
        f'Images: {len(names)}\n'
        f'Canvas: {width} x {height}\n'
        f'Scale: {OUTPUT_SCALE}\n'
        f'Feather width (source px): {FEATHER_PIXELS}\n'
        f'Comparison graphic: panorama_comparison_side_by_side.png\n'
        f'Note: the side-by-side comparison is generated at reduced resolution using the preview images.\n'
        f'Unblended compositing: later images overwrite earlier images in sequence.\n'
    )
    (OUTPUT_DIR / 'panorama_report.txt').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
