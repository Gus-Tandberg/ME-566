"""ME 566 Homework 3, Part 2. Run directly in an IDE.
Maps each image into the reference image coordinate system.
Requires: pip install opencv-python numpy
"""
from pathlib import Path
import csv
import re
import cv2
import numpy as np

# ================= USER SETTINGS =================
ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / 'turbine_blade'  # or Path(r'C:\your\images')
OUTPUT_DIR = ROOT / 'results' / 'part2_fixed'
REFERENCE_IMAGE = 4  # one-based image number in natural filename order
CALIBRATION_FILE = None  # or ROOT / 'camera_calibration.npz'
RATIO = 0.75
RANSAC_THRESHOLD = 6.0  # pixels at 2048px width; scales to destination width
MAX_ITERATIONS = 10000
CONFIDENCE = 0.995
MIN_INLIERS = 12
VALIDATION_FRACTION = 0.20
MAX_DRAW_MATCHES = 60
SIFT_FEATURES = 15000
DETECTION_WIDTH = 1407  # Feature detection only; homographies use original pixels.
SIFT_CONTRAST = 0.02
SIFT_OCTAVE_LAYERS = 3
SIFT_EDGE_THRESHOLD = 10
SIFT_SIGMA = 1.6
# Spatial constraints expressed as fractions of destination image dimensions.
USE_SPATIAL_MATCHING = False
# Sequence moves down the blade; features move UP in later images.
# Set to -1 for a sequence moving up the blade, or 0 for either direction.
SCAN_DIRECTION = 1
MAX_HORIZONTAL_SHIFT = 0.18
MIN_VERTICAL_SHIFT = 0.03
MAX_VERTICAL_SHIFT = 0.85
MATCH_BATCH_SIZE = 256  # limits memory used by BFMatcher's candidate mask
USE_CLAHE = True

USE_MASKS = True
MASK_DIR = ROOT / 'masks'
REDRAW_MASKS = False
MIN_VALIDATION_PERCENT = 40.0
MASK_PREVIEW_WIDTH = 1200
MASK_PREVIEW_HEIGHT = 750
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


def overlap(src_shape, dst_shape, H):
    # Project source footprint into destination coordinates; intersection over
    # destination area, and inverse-projected intersection over source area.
    def corners(shape):
        h, w = shape[:2]
        return np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    def fraction(a, b, matrix):
        c = corners(a)
        den = np.c_[c, np.ones(4)] @ matrix[2]
        if np.any(abs(den) < 1e-9) or np.min(den) * np.max(den) <= 0:
            return float('nan')
        p = project(c, matrix).astype(np.float32)
        q = corners(b)
        if not np.isfinite(p).all() or not cv2.isContourConvex(p):
            return float('nan')
        area, _ = cv2.intersectConvexConvex(p, q)
        return 100 * max(0, area) / (b[0] * b[1])
    return fraction(dst_shape, src_shape, np.linalg.inv(H)), fraction(src_shape, dst_shape, H)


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
    max_y = min(1.0, MAX_VERTICAL_SHIFT * gap)
    max_x = min(1.0, MAX_HORIZONTAL_SHIFT * gap)
    good = []
    eligible = 0
    for start in range(0, len(d1), MATCH_BATCH_SIZE):
        stop = min(len(d1), start + MATCH_BATCH_SIZE)
        dx = b[None,:,0] - a[start:stop,None,0]
        dy = b[None,:,1] - a[start:stop,None,1]
        allowed = np.abs(dx) <= max_x
        if sign:
            allowed &= (sign*dy >= MIN_VERTICAL_SHIFT) & (sign*dy <= max_y)
        else:
            allowed &= (np.abs(dy) >= MIN_VERTICAL_SHIFT) & (np.abs(dy) <= max_y)
        eligible += int(np.count_nonzero(allowed.sum(axis=1) >= 2))
        matches = matcher.knnMatch(d1[start:stop], d2, k=2,
                                   mask=np.ascontiguousarray(allowed, dtype=np.uint8))
        for pair in matches:
            if len(pair) == 2 and pair[0].distance < RATIO * pair[1].distance:
                m = pair[0]
                good.append(cv2.DMatch(m.queryIdx + start, m.trainIdx, m.distance))
    return good, eligible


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
    a, b = overlap(images[i].shape, images[j].shape, H)
    diag['validation_percent'] = 100*val_ok.mean()
    diag['reason'] = ('Accepted' if np.isfinite([a,b]).all() and diag['validation_percent'] >= MIN_VALIDATION_PERCENT else 'Invalid projected footprint' if not np.isfinite([a,b]).all() else 'Validation agreement below threshold')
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
    save_image(out / f'{tag}_matches.jpg', view)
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
    save_image(out / f'{tag}_validation.jpg', overlay)
    with (out / f'{tag}_points.csv').open('w', newline='') as f:
        writer = csv.writer(f); writer.writerow(['source_x','source_y','destination_x','destination_y','predicted_x','predicted_y','error_px','group'])
        train_set, inlier_set = set(train), set(inliers)
        for k, (p,q,r) in enumerate(zip(src,dst,project(src,H))):
            group = ('training_inlier' if k in inlier_set else 'training_outlier') if k in train_set else 'held_out'
            writer.writerow([*p,*q,*r,e[k],group])
    row = dict(source=i+1,destination=j+1,source_features=len(kp1),destination_features=len(kp2),ratio_matches=len(good),training_matches=len(train),training_inliers=len(inliers),inlier_percent=100*len(inliers)/len(train),training_mean_px=float(e[inliers].mean()),training_rms_px=float(np.sqrt(np.mean(e[inliers]**2))),validation_matches=len(val),validation_within_threshold=int(val_ok.sum()),validation_percent=100*val_ok.mean(),validation_rms_all_px=float(np.sqrt(np.mean(e[val]**2))),validation_rms_consistent_px=float(np.sqrt(np.mean(e[val][val_ok]**2))) if val_ok.any() else float('nan'),source_overlap_percent=a,destination_overlap_percent=b)
    np.savetxt(out / f'{tag}_H.txt', H, fmt='%.12g')
    return H, row


def main():
    paths = sorted([p for p in IMAGE_DIR.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}], key=natural_key)
    if len(paths) < 2: raise ValueError('At least two images are required.')
    ref = REFERENCE_IMAGE - 1
    if not 0 <= ref < len(paths): raise ValueError('Invalid REFERENCE_IMAGE')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Remove stale generated files from previous runs, not masks.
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
    print(f"Horizontal window: +/-{MAX_HORIZONTAL_SHIFT:.0%}; vertical window: {MIN_VERTICAL_SHIFT:.0%} to {MAX_VERTICAL_SHIFT:.0%}")
    print(f"CLAHE: {USE_CLAHE}; RANSAC threshold: {RANSAC_THRESHOLD} px at 2048px width")
    features = []
    # Separate mask caches for raw and undistorted image coordinates.
    import hashlib
    mode = 'raw' if CALIBRATION_FILE is None else 'cal_' + hashlib.sha256(Path(CALIBRATION_FILE).read_bytes()).hexdigest()[:12]
    for p, im in zip(paths, images):
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        scale = min(1.0, DETECTION_WIDTH / w)
        dw, dh = round(w * scale), round(h * scale)
        gray = cv2.resize(gray, (dw, dh), interpolation=cv2.INTER_AREA)
        if USE_CLAHE:
            gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)
        blade_mask = None
        if USE_MASKS:
            full_mask = make_mask(im, MASK_DIR / mode / (p.name + '.png'), p.name)
            blade_mask = cv2.resize(full_mask, (dw,dh), interpolation=cv2.INTER_NEAREST)
        # Detect first, limit AFTER masking, then compute only selected descriptors.
        kp = sift.detect(gray, blade_mask)
        raw_count = len(kp)
        kp = sorted(kp, key=lambda k: k.response, reverse=True)[:SIFT_FEATURES]
        kp, des = sift.compute(gray, kp) if kp else ([], None)
        # Recover full-resolution coordinates, including OpenCV resize pixel-center offset.
        sx, sy = w/dw, h/dh
        kp = [cv2.KeyPoint((k.pt[0]+.5)*sx-.5, (k.pt[1]+.5)*sy-.5,
                           k.size*(sx*sy)**.5, k.angle, k.response, k.octave, k.class_id)
              for k in kp]
        features.append((kp,des))
        print(f'{p.name}: detection {dw}x{dh}; {raw_count} masked features; {len(kp)} retained', flush=True)
    matrices = [None]*len(images); matrices[ref] = np.eye(3)
    routes = ['']*len(images); routes[ref] = 'identity'
    cache = {}; rows = []; diagnostics = []
    def pair(i,j):
        if (i,j) not in cache:
            cache[i,j] = estimate(i,j,images,features,OUTPUT_DIR,rng,diagnostics)
            if cache[i,j] is not None: rows.append(cache[i,j][1])
        return cache[i,j]
    # Try nearest registered neighbours first, then more distant links.
    # Retry unresolved images when new routes become available.
    def accepted(result):
        return (result is not None and result[1]['validation_percent'] >= MIN_VALIDATION_PERCENT
                and np.isfinite([result[1]['source_overlap_percent'],result[1]['destination_overlap_percent']]).all())
    # Test all adjacent pairs, even if a previous link fails. Cache results.
    for i in range(1, len(images)):
        pair(i, i-1)
    pending = sorted((k for k in range(len(images)) if k != ref), key=lambda k: abs(k-ref))
    while pending:
        progress = False
        for i in pending[:]:
            candidates = sorted((j for j in range(len(images)) if matrices[j] is not None), key=lambda j: abs(i-j))
            for j in candidates:
                result = pair(i,j)
                if not accepted(result): continue
                try:
                    H = normalize(matrices[j] @ result[0])
                    if not np.isfinite(overlap(images[i].shape,images[ref].shape,H)).all(): continue
                except (ValueError,np.linalg.LinAlgError,cv2.error): continue
                matrices[i] = H
                routes[i] = f'{i+1}->{ref+1} direct' if j == ref else f'{i+1}->{j+1}; {routes[j]}'
                print(paths[i].name, routes[i], flush=True)
                pending.remove(i); progress = True; break
        if not progress: break
    for i in pending: print(paths[i].name, 'FAILED: no reliable route')
    if diagnostics:
        with (OUTPUT_DIR/'pair_diagnostics.csv').open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(diagnostics[0])); w.writeheader(); w.writerows(diagnostics)
    if rows:
        with (OUTPUT_DIR/'pair_metrics.csv').open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (OUTPUT_DIR/'homographies.txt').open('w') as f:
        for i,H in enumerate(matrices):
            f.write(f'{paths[i].name}: {routes[i] or "FAILED"}\n{H}\n\n')
    valid = np.array([H is not None for H in matrices])
    np.savez(OUTPUT_DIR/'homographies.npz', H_to_reference=np.array([H if H is not None else np.full((3,3),np.nan) for H in matrices]), filenames=np.array([p.name for p in paths]), image_sizes=np.array([(im.shape[1],im.shape[0]) for im in images]), reference_index=ref, valid=valid, routes=np.array(routes), calibration_file=str(CALIBRATION_FILE or ''))
    # All-pair footprint overlap in each original image's coordinate system.
    with (OUTPUT_DIR/'all_pair_overlap.csv').open('w',newline='') as f:
        w = csv.writer(f); w.writerow(['image_a','image_b','percent_of_a','percent_of_b','over_80_percent'])
        for i in range(len(images)):
            for j in range(i+1,len(images)):
                if valid[i] and valid[j]:
                    a,b=overlap(images[i].shape,images[j].shape,np.linalg.inv(matrices[j])@matrices[i])
                    w.writerow([paths[i].name,paths[j].name,a,b,max(a,b)>80 if np.isfinite([a,b]).all() else 'unknown'])
    print(f'Results: {OUTPUT_DIR}')
    if not valid.all(): print('WARNING: Some images failed. Inspect matches before continuing to Part 3.')

if __name__ == '__main__':
    main()
