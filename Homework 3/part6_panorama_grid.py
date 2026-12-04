"""ME 566 HW3 Part 6: standalone panorama pipeline. Run in an IDE.
Dependencies: opencv-python, numpy, matplotlib. No OpenCV Stitcher.
Run once per sequence (at least ten images per extra-credit panorama).
"""
from pathlib import Path
import csv, re, math, hashlib
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

# ================= USER SETTINGS =================
ROOT = Path(__file__).resolve().parent
IMAGE_DIR = Path(r'C:\Users\Gus\Dropbox\UND School\Fall 2026\ME 566\Homework 3\Extra credit panoramas\passthrough') #change for each sequence
RESULTS_ROOT = ROOT / 'results' / 'part6'
MIN_IMAGES = 2  
REFERENCE_IMAGE = None  # automatic middle; or one-based image number
SCAN_ORIENTATION = 'horizontal'  # horizontal or vertical; does not rotate images
SCAN_DIRECTION = 0  # 1 right/down camera travel; -1 left/up; 0 either
USE_MASKS = True
REDRAW_MASKS = False
USE_DOWNSAMPLING = False
DETECTION_WIDTH = 2048  # used only when downsampling is enabled
USE_CLAHE = True
CALIBRATION_FILE = None  # or ROOT / 'camera_calibration.npz'
USE_SPATIAL_MATCHING = True  # orientation restricts candidates only if enabled
MAX_CROSS_SHIFT = 0.18
MIN_ALONG_SHIFT = 0.03
MAX_ALONG_SHIFT = 0.85
MATCH_BATCH_SIZE = 256
SIFT_FEATURES = 15000
USE_ANMS = False
ANMS_FEATURES = 3000
ANMS_ROBUSTNESS = 0.9
ANMS_CANDIDATES = 30000
# Grid selection takes precedence over ANMS when both are enabled.
USE_GRID_FEATURE_SELECTION = True
GRID_ROWS = 10
GRID_COLS = 8
MAX_FEATURES_PER_CELL = 200
USE_GRID_MATCH_SELECTION = True
MAX_MATCHES_PER_CELL = 30  # cap in both source and destination grids
EXCLUDE_BOTTOM_FRACTION = 0.0  # detection only; 0 disables
USE_INLIER_COVERAGE_CHECK = True
MIN_INLIER_X_SPAN = 0.15  # fraction of image width
MIN_INLIER_Y_SPAN = 0.25  # fraction of image height
MIN_INLIER_GRID_CELLS = 4
SIFT_CONTRAST = 0.02
SIFT_OCTAVE_LAYERS = 3
SIFT_EDGE_THRESHOLD = 10
SIFT_SIGMA = 1.6
RATIO = 0.75
RANSAC_THRESHOLD = 8.0  # scaled relative to destination width of 2048 px
MAX_ITERATIONS = 10000
CONFIDENCE = 0.995
MIN_INLIERS = 12
VALIDATION_FRACTION = 0.20
MIN_VALIDATION_PERCENT = 11.0
USE_INVERSE_ROUTES = True
MAX_DRAW_MATCHES = 60
MASK_PREVIEW_WIDTH = 1200
MASK_PREVIEW_HEIGHT = 750

# Output selection: save and show independently (show also generates files).
SAVE_MATCHES = True
SHOW_MATCHES = False
SAVE_VALIDATION = True
SHOW_VALIDATION = False
SAVE_MATCH_GRAPHICS = True
SHOW_MATCH_GRAPHICS = False
RESULTS_PER_GRAPHIC = 3
PANEL_WIDTH = 2400
SAVE_CANVAS = True
SHOW_CANVAS = False
SAVE_WARP = False
SHOW_WARP = False
IMAGE_NUMBER = None  # last image by default
SAVE_FULL = True
SHOW_FULL = False
SAVE_MASKED = True  # only generated if USE_MASKS is True
SHOW_MASKED = False
SAVE_UNBLENDED = True
SHOW_UNBLENDED = False
SAVE_COMPARISON = True
SHOW_COMPARISON = True
OUTPUT_SCALE = 1.0
FEATHER_PIXELS = 250
TILE_HEIGHT = 256
PREVIEW_MAX = 2200
PREVIEW_MAX_HEIGHT = 1800
COMPARISON_HEIGHT = 1200
COMPARISON_GAP = 30
LABEL_BAND = 90
BACKGROUND_COLOR = (245,245,245)
TEXT_COLOR = (20,20,20)
BORDER_COLOR = (80,80,80)
# =================================================
def make_mask(image, path, name):
    """Draw on the processed image (after optional calibration correction)."""
    h, w = image.shape[:2]
    if path.exists() and not REDRAW_MASKS:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is not None and mask.shape == (h, w) and np.any(mask):
            return np.where(mask > 127, 255, 0).astype(np.uint8)
    scale = min(1., MASK_PREVIEW_WIDTH/w, MASK_PREVIEW_HEIGHT/h)
    pw, ph = max(1, round(w*scale)), max(1, round(h*scale))
    preview = cv2.resize(image, (pw, ph), interpolation=cv2.INTER_AREA)
    points = []
    window = 'Blade mask - ' + name
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x,y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()
    cv2.setMouseCallback(window, click)
    print(f'Mask {name}: left click outline; right click undo; R reset; Enter save; Esc abort', flush=True)
    try:
        while True:
            frame = preview.copy()
            if len(points) >= 3:
                tint = frame.copy()
                cv2.fillPoly(tint, [np.array(points,np.int32)], (0,255,0))
                frame = cv2.addWeighted(frame, .75, tint, .25, 0)
            if len(points) >= 2:
                cv2.polylines(frame, [np.array(points,np.int32)], len(points)>=3, (0,255,0), 2)
            for x,y in points:
                cv2.circle(frame,(x,y),4,(0,255,255),-1)
            cv2.imshow(window,frame)
            key = cv2.waitKey(30) & 255
            if key in (27, ord('q')) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                raise SystemExit('Mask selection cancelled. Previously saved masks are retained.')
            if key in (ord('r'),ord('R')): points.clear()
            if key in (10,13,32) and len(points)>=3:
                polygon = np.rint(np.array(points)*[w/pw,h/ph]).astype(np.int32)
                polygon[:,0] = np.clip(polygon[:,0],0,w-1)
                polygon[:,1] = np.clip(polygon[:,1],0,h-1)
                mask = np.zeros((h,w),np.uint8)
                cv2.fillPoly(mask,[polygon],255)
                if cv2.countNonZero(mask) < 10: continue
                path.parent.mkdir(parents=True,exist_ok=True)
                save_image(path,mask)
                return mask
    finally:
        cv2.destroyWindow(window)


def natural_key(path):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)', path.name)]


def normalize(H):
    if not np.isfinite(H).all() or abs(H[2, 2]) < 1e-12:
        raise ValueError('Invalid homography normalization')
    return H / H[2, 2]


def project(points, H):
    return cv2.perspectiveTransform(np.asarray(points, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)


def errors(src, dst, H):
    return np.linalg.norm(project(src, H) - dst, axis=1)


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise IOError(f'Could not save {path}')


def footprint_ok(shape, H):
    h,w=shape[:2]
    q=np.array([[0,0,1],[w,0,1],[w,h,1],[0,h,1]],float) @ H.T
    den=q[:,2]
    return bool(np.isfinite(q).all() and np.all(abs(den)>1e-10) and den.min()*den.max()>0 and cv2.isContourConvex((q[:,:2]/den[:,None]).astype(np.float32)))


def match_descriptors(i, j, images, kp1, d1, kp2, d2):
    """Find the two nearest descriptors among spatially plausible candidates.

    Coordinates are normalized by image dimensions so images of different
    resolutions can be compared. A mask is built in batches, not for the
    entire descriptor matrix at once. Lowe's test is applied AFTER masking.
    """
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    if not USE_SPATIAL_MATCHING:
        return [p[0] for p in matcher.knnMatch(d1, d2, k=2)
                if len(p) == 2 and p[0].distance < RATIO * p[1].distance], len(d1)
    h1, w1 = images[i].shape[:2]
    h2, w2 = images[j].shape[:2]
    a = np.asarray([k.pt for k in kp1], np.float32) / np.float32([w1,h1])
    b = np.asarray([k.pt for k in kp2], np.float32) / np.float32([w2,h2])
    # For a downward scan, a later source image maps DOWN into an earlier
    # destination image. Reverse comparisons require the opposite sign.
    sign = SCAN_DIRECTION * (1 if i > j else -1)
    # Allow larger displacement for nonadjacent images, without requiring it.
    gap = abs(i-j)
    max_y = min(1.0, MAX_ALONG_SHIFT * gap)
    max_x = min(1.0, MAX_CROSS_SHIFT * gap)
    good = []
    eligible = 0
    for start in range(0, len(d1), MATCH_BATCH_SIZE):
        stop = min(len(d1), start + MATCH_BATCH_SIZE)
        dx = b[None,:,0] - a[start:stop,None,0]
        dy = b[None,:,1] - a[start:stop,None,1]
        if SCAN_ORIENTATION == "horizontal": dx, dy = dy, dx
        allowed = np.abs(dx) <= max_x
        if sign:
            allowed &= (sign*dy >= MIN_ALONG_SHIFT) & (sign*dy <= max_y)
        else:
            allowed &= (np.abs(dy) >= MIN_ALONG_SHIFT) & (np.abs(dy) <= max_y)
        eligible += int(np.count_nonzero(allowed.sum(axis=1) >= 2))
        matches = matcher.knnMatch(d1[start:stop], d2, k=2,
                                   mask=np.ascontiguousarray(allowed, dtype=np.uint8))
        for pair in matches:
            if len(pair) == 2 and pair[0].distance < RATIO * pair[1].distance:
                m = pair[0]
                good.append(cv2.DMatch(m.queryIdx + start, m.trainIdx, m.distance))
    return good, eligible


def grid_cell(point, shape):
    h, w = shape[:2]
    x, y = point
    return (max(0, min(GRID_ROWS-1, int(y*GRID_ROWS/h))),
            max(0, min(GRID_COLS-1, int(x*GRID_COLS/w))))


def grid_features(keypoints, shape):
    counts = {}
    selected = []
    for k in sorted(keypoints, key=lambda k: k.response, reverse=True):
        cell = grid_cell(k.pt, shape)
        if counts.get(cell, 0) >= MAX_FEATURES_PER_CELL:
            continue
        selected.append(k)
        counts[cell] = counts.get(cell, 0) + 1
        if len(selected) >= SIFT_FEATURES:
            break
    return selected


def grid_matches(matches, kp1, kp2, shape1, shape2):
    counts1, counts2 = {}, {}
    selected = []
    for m in sorted(matches, key=lambda m: m.distance):
        a = grid_cell(kp1[m.queryIdx].pt, shape1)
        b = grid_cell(kp2[m.trainIdx].pt, shape2)
        if counts1.get(a, 0) >= MAX_MATCHES_PER_CELL or counts2.get(b, 0) >= MAX_MATCHES_PER_CELL:
            continue
        selected.append(m)
        counts1[a] = counts1.get(a, 0) + 1
        counts2[b] = counts2.get(b, 0) + 1
    return selected


def inlier_coverage(points, shape):
    h, w = shape[:2]
    if len(points) == 0:
        return 0., 0., 0
    span = np.ptp(points, axis=0) / [w, h]
    return float(span[0]), float(span[1]), len({grid_cell(p, shape) for p in points})


def coverage_ok(points, shape):
    x, y, cells = inlier_coverage(points, shape)
    return x >= MIN_INLIER_X_SPAN and y >= MIN_INLIER_Y_SPAN and cells >= MIN_INLIER_GRID_CELLS


def estimate(i, j, images, features, out, rng, diagnostics):
    # Direction: source i -> destination j.
    kp1, d1 = features[i]; kp2, d2 = features[j]
    diag = dict(source=i+1,destination=j+1,source_features=len(kp1),destination_features=len(kp2),eligible_source_features=0,ratio_matches=0,unique_matches=0,training_inliers=0,validation_percent='',reason='')
    diagnostics.append(diag)
    def reject(reason):
        diag['reason'] = reason
        print(f'  {i+1}->{j+1}: {reason}', flush=True)
        return None
    if d1 is None or d2 is None or len(d2) < 2:
        return reject('Insufficient descriptors')
    good, eligible = match_descriptors(i, j, images, kp1, d1, kp2, d2)
    diag['eligible_source_features'] = eligible
    diag['ratio_matches'] = len(good)
    # Enforce unique destination keypoints, retaining the closest match.
    unique = {}
    for m in sorted(good, key=lambda m: m.distance):
        unique.setdefault(m.trainIdx, m)
    good = list(unique.values())
    diag['unique_matches'] = len(good)
    if USE_GRID_MATCH_SELECTION:
        good = grid_matches(good, kp1, kp2, images[i].shape, images[j].shape)
    diag['balanced_matches'] = len(good)
    if len(good) < MIN_INLIERS + 4:
        return reject(f"Only {len(good)} unique matches")
    src = np.float64([kp1[m.queryIdx].pt for m in good])
    dst = np.float64([kp2[m.trainIdx].pt for m in good])
    order = np.random.default_rng(42 + 1009*i + j).permutation(len(good))
    nval = max(4, int(len(good) * VALIDATION_FRACTION))
    val, train = order[:nval], order[nval:]
    threshold = RANSAC_THRESHOLD * images[j].shape[1] / 2048.0
    H, mask = cv2.findHomography(src[train], dst[train], cv2.RANSAC,
                                threshold, maxIters=MAX_ITERATIONS,
                                confidence=CONFIDENCE)
    if H is None or mask is None:
        return reject("RANSAC failed to estimate homography")
    try: H = normalize(H)
    except ValueError: return reject("Invalid homography normalization")
    inliers = train[mask.ravel().astype(bool)]
    diag['training_inliers'] = len(inliers)
    if len(inliers) < MIN_INLIERS or abs(np.linalg.det(H)) < 1e-12:
        return reject(f"{len(good)} unique matches; insufficient inliers ({len(inliers)}) or singular homography")
    e = errors(src, dst, H)
    val_ok = e[val] <= threshold
    geometry_ok = footprint_ok(images[i].shape, H) and footprint_ok(images[j].shape, np.linalg.inv(H))
    src_cov = inlier_coverage(src[inliers], images[i].shape)
    dst_cov = inlier_coverage(dst[inliers], images[j].shape)
    for label, cov in (('source',src_cov), ('destination',dst_cov)):
        diag[label+'_inlier_x_span'] = cov[0]
        diag[label+'_inlier_y_span'] = cov[1]
        diag[label+'_inlier_cells'] = cov[2]
    coverage_pass = (not USE_INLIER_COVERAGE_CHECK or
                     (coverage_ok(src[inliers], images[i].shape) and
                      coverage_ok(dst[inliers], images[j].shape)))
    geometry_ok = geometry_ok and coverage_pass
    diag['validation_percent'] = 100*val_ok.mean()
    diag['reason'] = ('Accepted' if geometry_ok and diag['validation_percent'] >= MIN_VALIDATION_PERCENT else 'Insufficient inlier spatial coverage' if not coverage_pass else 'Invalid projected footprint' if not geometry_ok else 'Validation agreement below threshold')
    print(f"  {i+1}->{j+1}: {len(good)} matches, {len(inliers)} inliers, {diag['validation_percent']:.1f}% validation: {diag['reason']}", flush=True)
    tag = f'image_{i+1:03d}_to_{j+1:03d}'
    # Green training inliers, red training outliers; held-out matches separate.
    chosen = list(inliers[:MAX_DRAW_MATCHES])
    bad = list(train[~mask.ravel().astype(bool)][:MAX_DRAW_MATCHES // 3])
    view = cv2.drawMatches(images[i], kp1, images[j], kp2,
                           [good[k] for k in chosen], None, matchColor=(0,255,0),
                           flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    offset = images[i].shape[1]
    thickness = max(2, round(max(images[i].shape[:2])/700))
    radius = max(6, thickness*3)
    for k in chosen:
        p = tuple(np.rint(src[k]).astype(int)); q = tuple(np.rint(dst[k]+[offset,0]).astype(int))
        cv2.line(view,p,q,(0,255,0),thickness,cv2.LINE_AA)
        cv2.circle(view,p,radius,(0,255,0),thickness)
        cv2.circle(view,q,radius,(0,255,0),thickness)
    for k in bad:
        p = tuple(np.rint(src[k]).astype(int)); q = tuple(np.rint(dst[k] + [offset,0]).astype(int))
        cv2.line(view, p, q, (0,0,255), thickness, cv2.LINE_AA)
    if SAVE_MATCHES or SHOW_MATCHES or SAVE_MATCH_GRAPHICS or SHOW_MATCH_GRAPHICS: save_image(out / f'{tag}_matches.jpg', view)
    # Held-out prediction overlay: observed green, predicted magenta.
    overlay = images[j].copy()
    predicted = project(src[val], H)
    h,w = overlay.shape[:2]
    for k, p in zip(val[:MAX_DRAW_MATCHES], predicted[:MAX_DRAW_MATCHES]):
        q = tuple(np.rint(dst[k]).astype(int))
        cv2.circle(overlay, q, radius, (0,255,0), thickness)
        if np.isfinite(p).all() and 0 <= p[0] < w and 0 <= p[1] < h:
            r = tuple(np.rint(p).astype(int))
            cv2.drawMarker(overlay, r, (255,0,255), cv2.MARKER_CROSS, radius*2, thickness)
            cv2.line(overlay, q, r, (0,255,255), thickness)
    if SAVE_VALIDATION or SHOW_VALIDATION: save_image(out / f'{tag}_validation.jpg', overlay)
    with (out / f'{tag}_points.csv').open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['source_x','source_y','destination_x','destination_y','predicted_x','predicted_y','error_px','group'])
        train_set, inlier_set = set(train), set(inliers)
        for k, (p,q,r) in enumerate(zip(src,dst,project(src,H))):
            group = ('training_inlier' if k in inlier_set else 'training_outlier') if k in train_set else 'held_out'
            writer.writerow([*p,*q,*r,e[k],group])
    row = dict(source=i+1,destination=j+1,source_features=len(kp1),destination_features=len(kp2),ratio_matches=len(good),training_matches=len(train),training_inliers=len(inliers),inlier_percent=100*len(inliers)/len(train),training_mean_px=float(e[inliers].mean()),training_rms_px=float(np.sqrt(np.mean(e[inliers]**2))),validation_matches=len(val),validation_within_threshold=int(val_ok.sum()),validation_percent=100*val_ok.mean(),validation_rms_all_px=float(np.sqrt(np.mean(e[val]**2))),validation_rms_consistent_px=float(np.sqrt(np.mean(e[val][val_ok]**2))) if val_ok.any() else float('nan'),geometry_ok=geometry_ok)
    np.savetxt(out / f'{tag}_H.txt', H, fmt='%.12g')
    return H, row, (src[val].copy(), dst[val].copy())

def anms(keypoints):
    if not keypoints:
        return []

    # Sort by feature response.
    kp = sorted(
        keypoints,
        key=lambda k: k.response,
        reverse=True
    )[:ANMS_CANDIDATES]

    if len(kp) <= ANMS_FEATURES:
        return kp

    points = np.array(
        [k.pt for k in kp],
        dtype=np.float32
    )

    responses = np.array(
        [k.response for k in kp],
        dtype=np.float32
    )

    radii = np.full(len(kp), np.inf)

    for i in range(1, len(kp)):
        stronger = (
            responses[:i] >
            responses[i] / ANMS_ROBUSTNESS
        )

        if np.any(stronger):
            differences = (
                points[:i][stronger] - points[i]
            )

            distances = np.sum(
                differences**2, axis=1
            )

            radii[i] = np.min(distances)

    selected = np.argsort(
        -radii, kind='stable'
    )[:ANMS_FEATURES]

    return [kp[i] for i in selected]

def register():
    paths = sorted([p for p in IMAGE_DIR.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}], key=natural_key)
    if len(paths) < MIN_IMAGES: raise ValueError(f'At least {MIN_IMAGES} images are required.')
    ref = (len(paths)-1)//2 if REFERENCE_IMAGE is None else REFERENCE_IMAGE - 1
    if not 0 <= ref < len(paths): raise ValueError('Invalid REFERENCE_IMAGE')
    for pattern in ('image_*_to_*_*.jpg','image_*_to_*_*.csv','image_*_to_*_H.txt','pair_metrics.csv','pair_diagnostics.csv','homographies.txt','homographies.npz','all_pair_overlap.csv'):
        for old in OUTPUT_DIR.glob(pattern): old.unlink()
    cv2.setRNGSeed(42); rng = np.random.default_rng(42)
    images = []
    for p in paths:
        im = cv2.imread(str(p))
        if im is None: raise IOError(f'Cannot read {p}')
        if CALIBRATION_FILE is not None:
            with np.load(CALIBRATION_FILE) as c:
                K = c['camera_matrix']; D = c['distortion_coefficients'] if 'distortion_coefficients' in c else c['dist_coeffs']
                if 'image_size' in c and tuple(c['image_size'].ravel()) != (im.shape[1], im.shape[0]):
                    raise ValueError('Calibration resolution does not match image')
                im = cv2.undistort(im, K, D)
        images.append(im)
    sift = cv2.SIFT_create(
        nfeatures=0,
        nOctaveLayers=SIFT_OCTAVE_LAYERS,
        contrastThreshold=SIFT_CONTRAST,
        edgeThreshold=SIFT_EDGE_THRESHOLD,
        sigma=SIFT_SIGMA
    )

    print("\nActual SIFT settings:")
    print(f"Contrast threshold: {sift.getContrastThreshold()}")
    print(f"Octave layers: {sift.getNOctaveLayers()}")
    print(f"Edge threshold: {sift.getEdgeThreshold()}")
    print(f"Sigma: {sift.getSigma()}")
    print(f"Maximum features: {sift.getNFeatures()}\n")
    print(f"Spatial matching: {USE_SPATIAL_MATCHING}; scan direction: {SCAN_DIRECTION}")
    print(f"Orientation: {SCAN_ORIENTATION}; cross window: {MAX_CROSS_SHIFT:.0%}; along window: {MIN_ALONG_SHIFT:.0%} to {MAX_ALONG_SHIFT:.0%}")
    print(f"CLAHE: {USE_CLAHE}; RANSAC threshold: {RANSAC_THRESHOLD} px at 2048px width")
    features = []
    # Separate mask caches for raw and undistorted image coordinates.
    import hashlib
    mode = 'raw' if CALIBRATION_FILE is None else 'cal_' + hashlib.sha256(Path(CALIBRATION_FILE).read_bytes()).hexdigest()[:12]
    for p, im in zip(paths, images):
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        scale = min(1.0, DETECTION_WIDTH / w) if USE_DOWNSAMPLING else 1.0
        dw, dh = max(1,round(w * scale)), max(1,round(h * scale))
        gray = cv2.resize(gray, (dw, dh), interpolation=cv2.INTER_AREA)
        if USE_CLAHE:
            gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)
        blade_mask = None
        if USE_MASKS:
            full_mask = make_mask(im, MASK_DIR / mode / (p.name + '.png'), p.name)
            blade_mask = cv2.resize(full_mask, (dw,dh), interpolation=cv2.INTER_NEAREST)
        # Exclude floor from detection only; do not modify saved polygon masks or source pixels.
        if EXCLUDE_BOTTOM_FRACTION > 0:
            if blade_mask is None:
                blade_mask = np.full((dh,dw),255,np.uint8)
            blade_mask[int(dh*(1-EXCLUDE_BOTTOM_FRACTION)):, :] = 0
        # Detect first, limit AFTER masking, then compute only selected descriptors.
        kp = sift.detect(gray, blade_mask)
        raw_count = len(kp)
        if USE_GRID_FEATURE_SELECTION:
            kp = grid_features(kp, gray.shape)
        elif USE_ANMS:
            kp = anms(kp)
        else:
            kp = sorted(kp, key=lambda k: k.response, reverse=True)[:SIFT_FEATURES]
        kp, des = sift.compute(gray, kp) if kp else ([], None)
        # Recover full-resolution coordinates, including OpenCV resize pixel-center offset.
        sx, sy = w/dw, h/dh
        kp = [cv2.KeyPoint((k.pt[0]+.5)*sx-.5, (k.pt[1]+.5)*sy-.5,
                           k.size*(sx*sy)**.5, k.angle, k.response, k.octave, k.class_id)
              for k in kp]
        features.append((kp,des))
        print(f'{p.name}: detection {dw}x{dh}; {raw_count} detected features; {len(kp)} retained (grid={USE_GRID_FEATURE_SELECTION}, ANMS={USE_ANMS and not USE_GRID_FEATURE_SELECTION})', flush=True)
    matrices = [None]*len(images); matrices[ref] = np.eye(3)
    routes = ['']*len(images); routes[ref] = 'identity'
    cache = {}; rows = []; diagnostics = []
    def pair(i,j):
        if (i,j) not in cache:
            cache[i,j] = estimate(i,j,images,features,OUTPUT_DIR,rng,diagnostics)
            if cache[i,j] is not None: rows.append(cache[i,j][1])
        return cache[i,j]
    def accepted(result):
        return (result is not None and result[1]['validation_percent'] >= MIN_VALIDATION_PERCENT
                and result[1]['geometry_ok'])
    inverse_cache = {}
    def inverse_pair(i,j):
        # Reuse only an accepted j->i fit. Validate on its original held-out
        # correspondences in the reverse direction, in destination pixels.
        if not USE_INVERSE_ROUTES: return None
        if (i,j) in inverse_cache: return inverse_cache[i,j]
        reverse = cache.get((j,i))
        if not accepted(reverse): return None
        inverse_cache[i,j] = None
        try:
            H = normalize(np.linalg.inv(reverse[0]))
            src, dst = reverse[2]
            threshold = RANSAC_THRESHOLD * images[j].shape[1] / 2048.0
            agreement = 100 * np.mean(errors(dst, src, H) <= threshold)
            geometry_ok = footprint_ok(images[i].shape,H) and footprint_ok(images[j].shape,reverse[0])
            ok = geometry_ok and agreement >= MIN_VALIDATION_PERCENT
            diag = dict(source=i+1,destination=j+1,source_features=len(features[i][0]),destination_features=len(features[j][0]),eligible_source_features='',ratio_matches='',unique_matches='',training_inliers=reverse[1]['training_inliers'],validation_percent=agreement,reason='Accepted inverse' if ok else 'Rejected inverse (validation or geometry)')
            diagnostics.append(diag)
            print(f'  {i+1}->{j+1}: inverse of {j+1}->{i+1}; {agreement:.1f}% reverse validation: {diag["reason"]}',flush=True)
            if ok:
                inverse_cache[i,j] = H
                np.savetxt(OUTPUT_DIR / f'image_{i+1:03d}_to_{j+1:03d}_inverse_H.txt',H,fmt='%.12g')
        except (ValueError,np.linalg.LinAlgError,cv2.error): pass
        return inverse_cache[i,j]
    def route_pair(i,j):
        direct = cache.get((i,j))
        if accepted(direct): return direct[0], 'direct fit'
        inverse = inverse_pair(i,j)
        if inverse is not None: return inverse, 'validated inverse'
        direct = pair(i,j)
        if accepted(direct): return direct[0], 'direct fit'
        if USE_INVERSE_ROUTES:
            pair(j,i)
            inverse = inverse_pair(i,j)
            if inverse is not None: return inverse, 'validated inverse'
        return None
    # Test all adjacent pairs, even if a previous link fails. Cache results.
    for i in range(1, len(images)):
        pair(i, i-1)
    pending = sorted((k for k in range(len(images)) if k != ref), key=lambda k: abs(k-ref))
    while pending:
        progress = False
        for i in pending[:]:
            candidates = sorted((j for j in range(len(images)) if matrices[j] is not None), key=lambda j: abs(i-j))
            for j in candidates:
                result = route_pair(i,j)
                if result is None: continue
                try:
                    H = normalize(matrices[j] @ result[0])
                    if not footprint_ok(images[i].shape,H): continue
                except (ValueError,np.linalg.LinAlgError,cv2.error): continue
                matrices[i] = H
                routes[i] = f'{i+1}->{j+1} ({result[1]}); {routes[j]}'
                print(paths[i].name, routes[i], flush=True)
                pending.remove(i); progress = True; break
        if not progress: break
    for i in pending: print(paths[i].name, 'FAILED: no reliable route')
    if diagnostics:
        with (OUTPUT_DIR/'pair_diagnostics.csv').open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in diagnostics for k in row))); w.writeheader(); w.writerows(diagnostics)
    if rows:
        with (OUTPUT_DIR/'pair_metrics.csv').open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (OUTPUT_DIR/'homographies.txt').open('w') as f:
        for i,H in enumerate(matrices):
            f.write(f'{paths[i].name}: {routes[i] or "FAILED"}\n{H}\n\n')
    valid = np.array([H is not None for H in matrices])
    np.savez(OUTPUT_DIR/'homographies.npz', H_to_reference=np.array([H if H is not None else np.full((3,3),np.nan) for H in matrices]), filenames=np.array([p.name for p in paths]), image_sizes=np.array([(im.shape[1],im.shape[0]) for im in images]), reference_index=ref, valid=valid, routes=np.array(routes), calibration_file=str(CALIBRATION_FILE or ''))
    if not valid.all():
        raise RuntimeError('Registration failed for: '+', '.join(paths[i].name for i in pending)+'. See pair_diagnostics.csv.')
def geometry():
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
    if not (SAVE_CANVAS or SHOW_CANVAS): return
    fig, ax = plt.subplots(figsize=(12, 7) if SCAN_ORIENTATION == "horizontal" else (9, 11), layout='constrained')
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
    plt.close(fig)


def warp_demo():
    with np.load(GEOMETRY_FILE, allow_pickle=False) as d:
        names = d['filenames']
        i = len(names)-1 if IMAGE_NUMBER is None else IMAGE_NUMBER - 1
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
    tag = f'image_{i+1:03d}'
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
    cv2.putText(preview, f'Image {i+1}: warped onto canvas', (12,25), cv2.FONT_HERSHEY_SIMPLEX, .55, (0,0,0), 1, cv2.LINE_AA)
    cv2.putText(preview, f'{width:,} x {height:,} px | Contained: YES', (12,48), cv2.FONT_HERSHEY_SIMPLEX, .5, (0,0,0), 1, cv2.LINE_AA)
    save(OUTPUT_DIR / f'{tag}_preview.png', preview)
    report = (f'Image {i+1}: {name}\nSource: {w} x {h} pixels\n'
              f'Canvas: {width} x {height} pixels\nCanvas homography:\n{H}\n'
              f'Transformed corners (TL, TR, BR, BL):\n{xy}\n'
              f'Footprint minimum (x,y): {lo}\nFootprint maximum (x,y): {hi}\n'
              f'Entire geometric footprint contained: {contained}\n')
    (OUTPUT_DIR / f'{tag}_warp_report.txt').write_text(report, encoding='utf-8')
    print(report)
    print(f'Saved to {OUTPUT_DIR}')


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise IOError(f'Cannot write {path}')


def project_checked(points, H):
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
    band=np.full((LABEL_BAND,image.shape[1],3),BACKGROUND_COLOR,np.uint8)
    for j,line in enumerate(label.split('\n')):
        scale=1.0
        while cv2.getTextSize(line,cv2.FONT_HERSHEY_SIMPLEX,scale,1)[0][0]>image.shape[1]-12 and scale>0.15: scale*=0.9
        tw,th=cv2.getTextSize(line,cv2.FONT_HERSHEY_SIMPLEX,scale,1)[0]
        cv2.putText(band,line,((image.shape[1]-tw)//2,28+j*32),cv2.FONT_HERSHEY_SIMPLEX,scale,TEXT_COLOR,1,cv2.LINE_AA)
    return np.vstack([band,image])


def build_side_by_side(entries, output_path):
    panels = []
    labels = []
    for label, image in entries:
        h, w = image.shape[:2]
        scale = min(COMPARISON_HEIGHT / h, 1400 / w)
        new_w = max(1, int(round(w * scale)))
        resized = cv2.resize(image, (new_w, max(1,round(h*scale))), interpolation=cv2.INTER_AREA)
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


def panoramas():
    if not 0 < OUTPUT_SCALE <= 1 or FEATHER_PIXELS <= 0 or TILE_HEIGHT <= 0:
        raise ValueError('Invalid scale, feather width or tile height')
    with np.load(GEOMETRY_FILE, allow_pickle=False) as d:
        names = d['filenames']
        sizes = d['image_sizes']
        matrices = d['H_to_canvas']
        valid = d['valid']
        W, H = map(int, d['canvas_size'])
        calibration = str(d['calibration_file'])
    if len(names) < MIN_IMAGES or not valid.all():
        raise ValueError(f'Need at least {MIN_IMAGES} successfully registered images.')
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
        q = project_checked(corners(w, h), M)
        lo, hi = q.min(0), q.max(0)
        if np.any(lo < -1e-5) or np.any(hi > [width + 1e-5, height + 1e-5]):
            raise ValueError(f'Outside canvas: {name}')
        x0, y0 = np.maximum(0, np.floor(lo).astype(int) - 2)
        x1, y1 = np.minimum([width, height], np.ceil(hi).astype(int) + 2)
        mask = None
        if USE_MASKS and (SAVE_MASKED or SHOW_MASKED or SAVE_COMPARISON or SHOW_COMPARISON):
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

    outputs=[]
    comparison=SAVE_COMPARISON or SHOW_COMPARISON
    variants=[('Full panorama\n(no mask, feather blended)','panorama_full.png',False,False,SAVE_FULL or SHOW_FULL or comparison),
              ('Masked panorama\n(masked, feather blended)','panorama_blade_only.png',True,False,USE_MASKS and (SAVE_MASKED or SHOW_MASKED or comparison)),
              ('Unblended panorama\n(no mask, no feather blending)','panorama_unblended.png',False,True,SAVE_UNBLENDED or SHOW_UNBLENDED or comparison)]
    for label,filename,masked,unblended,enabled in variants:
        if not enabled: continue
        if masked and missing: raise RuntimeError('Missing masks: '+', '.join(missing))
        _,preview=blend(records,width,height,OUTPUT_DIR/filename,masked,unblended)
        outputs.append((label,cv2.imread(str(preview))))
    if comparison and outputs: build_side_by_side(outputs,OUTPUT_DIR/'panorama_comparison_side_by_side.png')
    (OUTPUT_DIR/'panorama_report.txt').write_text(f'Images: {len(names)}\nCanvas: {width} x {height}\nScale: {OUTPUT_SCALE}\nFeather width: {FEATHER_PIXELS} source px\nOrientation: {SCAN_ORIENTATION}\nMasking: {USE_MASKS}\nDownsampling: {USE_DOWNSAMPLING}\nCLAHE: {USE_CLAHE}\nGrid features: {USE_GRID_FEATURE_SELECTION}\nGrid matches: {USE_GRID_MATCH_SELECTION}\nBottom detection exclusion: {EXCLUDE_BOTTOM_FRACTION}\nInlier coverage check: {USE_INLIER_COVERAGE_CHECK}\n',encoding='utf-8')
def match_graphics():
    if RESULTS_PER_GRAPHIC not in (3, 4):
        raise ValueError('RESULTS_PER_GRAPHIC must be 3 or 4')
    pairs = {}
    for path in OUTPUT_DIR.iterdir():
        m = re.fullmatch(r'image_(\d+)_to_(\d+)_matches\.(jpg|jpeg|png)', path.name, re.I)
        if not m:
            continue
        a, b = map(int, m.group(1, 2))
        if abs(a-b) != 1:
            continue
        key = min(a,b)
        # Prefer higher -> lower, matching the adjacent-pair estimation pass.
        if key not in pairs or a > b:
            pairs[key] = (a,b,path)
    results = [pairs[k] for k in sorted(pairs)]
    if not results:
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Balance groups so six results become two figures of three.
    count = math.ceil(len(results)/RESULTS_PER_GRAPHIC)
    groups = np.array_split(np.arange(len(results)), count)
    for page, group in enumerate(groups, 1):
        panels = []
        for idx in group:
            a,b,path = results[int(idx)]
            im = cv2.imread(str(path))
            if im is None:
                raise IOError(f'Cannot read {path}')
            h,w = im.shape[:2]
            scale = min(1.0, PANEL_WIDTH/w)
            im = cv2.resize(im,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA) if scale < 1 else im
            panel = np.full((im.shape[0]+90,PANEL_WIDTH+40,3),255,np.uint8)
            x = (panel.shape[1]-im.shape[1])//2
            panel[70:70+im.shape[0],x:x+im.shape[1]] = im
            label = f'({chr(97+int(idx))})  Image {a} to Image {b}' if idx < 26 else f'({int(idx)+1})  Image {a} to Image {b}'
            cv2.putText(panel,label,(20,48),cv2.FONT_HERSHEY_SIMPLEX,1.3,(0,0,0),2,cv2.LINE_AA)
            panels.append(panel)
        figure = np.vstack(panels)
        out = OUTPUT_DIR / f'match_figure_{page:02d}.png'
        if not cv2.imwrite(str(out),figure):
            raise IOError(f'Cannot write {out}')
        print(f'Saved {out}')



def main():
    global OUTPUT_DIR, MASK_DIR, INPUT_FILE, GEOMETRY_FILE
    if not 0 <= EXCLUDE_BOTTOM_FRACTION < 1:
        raise ValueError('EXCLUDE_BOTTOM_FRACTION must be in [0, 1).')
    if min(GRID_ROWS, GRID_COLS, MAX_FEATURES_PER_CELL, MAX_MATCHES_PER_CELL) < 1:
        raise ValueError('Grid dimensions and limits must be positive.')
    if SCAN_ORIENTATION not in ('horizontal','vertical') or SCAN_DIRECTION not in (-1,0,1):
        raise ValueError('Invalid orientation or scan direction')
    OUTPUT_DIR = RESULTS_ROOT / IMAGE_DIR.name
    MASK_DIR = OUTPUT_DIR / 'masks'
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    INPUT_FILE=OUTPUT_DIR/'homographies.npz'
    GEOMETRY_FILE=OUTPUT_DIR/'canvas_geometry.npz'
    # Remove stale generated outputs, retain saved masks.
    for pattern in ('panorama_*.png','match_figure_*.png','canvas_boundaries.png','canvas_geometry.npz','image_*_warped.png','image_*_preview.png','image_*_warp_report.txt'):
        for old in OUTPUT_DIR.glob(pattern): old.unlink()
    register()
    if SAVE_MATCH_GRAPHICS or SHOW_MATCH_GRAPHICS: match_graphics()
    geometry()
    if SAVE_WARP or SHOW_WARP: warp_demo()
    if any((SAVE_FULL,SHOW_FULL,SAVE_MASKED,SHOW_MASKED,SAVE_UNBLENDED,SHOW_UNBLENDED,SAVE_COMPARISON,SHOW_COMPARISON)): panoramas()
    patterns=[(SHOW_MATCHES,'image_*_matches.jpg'),(SHOW_VALIDATION,'image_*_validation.jpg'),(SHOW_MATCH_GRAPHICS,'match_figure_*.png'),(SHOW_CANVAS,'canvas_boundaries.png'),(SHOW_WARP,'image_*_preview.png'),(SHOW_FULL,'panorama_full_preview.png'),(SHOW_MASKED,'panorama_blade_only_preview.png'),(SHOW_UNBLENDED,'panorama_unblended_preview.png'),(SHOW_COMPARISON,'panorama_comparison_side_by_side.png')]
    for enabled,pattern in patterns:
        if enabled:
            for path in sorted(OUTPUT_DIR.glob(pattern)):
                im=cv2.imread(str(path)); scale=min(1,1400/im.shape[1],800/im.shape[0]); im=cv2.resize(im,(max(1,round(im.shape[1]*scale)),max(1,round(im.shape[0]*scale))),interpolation=cv2.INTER_AREA)
                cv2.imshow(path.name,im); key=cv2.waitKey(0)&255; cv2.destroyAllWindows()
                if key==27: return
    print(f'Finished: {OUTPUT_DIR}')

if __name__=='__main__': main()
