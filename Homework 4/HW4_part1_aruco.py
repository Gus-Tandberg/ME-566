from pathlib import Path
import csv
import re
import cv2
import numpy as np

# EDIT THESE SETTINGS IN YOUR IDE
INPUT_PATH = Path(r'C:\Users\Gus\Dropbox\UND School\Fall 2026\ME 566\Homework 4\Arducam1_24in_linearmotion_5insqs_slow.avi')  # video, image, or image folder
CALIBRATION_PATH = Path(r'C:\Users\Gus\Dropbox\UND School\Fall 2026\ME 566\Homework 4\camera_calibration.npz')
OUTPUT_DIR = Path(r'C:\Data\HW4_part1_results')
DICTIONARY = 'DICT_4X4_50'  # change to the dictionary used to print markers
MARKER_SIZE_MM = 50.8  # outer black square, excluding white margin
AXIS_LENGTH_MM = 25.4
CALIBRATION_SIZE = None  # (width, height) in pixels, if known; e.g. (1456, 1088)
SHOW_PREVIEW = True
SAVE_VIDEO = True


def load_calibration():
    with np.load(CALIBRATION_PATH) as data:
        def get(*keys):
            for key in keys:
                if key in data:
                    return np.asarray(data[key], dtype=np.float64)
            raise KeyError(f'Missing {keys}; available keys: {data.files}')
        K = get('camera_matrix', 'K', 'mtx').reshape(3, 3)
        D = get('distortion_coefficients', 'dist_coeffs', 'dist_coeff', 'distortion', 'dist').reshape(-1, 1)
    return K, D


def natural_key(path):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)', path.name)]


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)
    K, D = load_calibration()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    h = MARKER_SIZE_MM / 2
    # IPPE_SQUARE requires this exact corner order: TL, TR, BR, BL.
    object_points = np.array([[-h,h,0], [h,h,0], [h,-h,0], [-h,-h,0]], dtype=np.float64)
    extensions = {'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}
    cap = writer = None
    image_mode = INPUT_PATH.is_dir() or INPUT_PATH.suffix.lower() in extensions
    if image_mode:
        paths = sorted((p for p in INPUT_PATH.iterdir() if p.suffix.lower() in extensions), key=natural_key) if INPUT_PATH.is_dir() else [INPUT_PATH]
        if not paths:
            raise ValueError('No images found')
        def frames():
            for i, path in enumerate(paths):
                frame = cv2.imread(str(path))
                if frame is None:
                    print(f'Cannot read {path}'); continue
                yield i, None, path.name, frame
    else:
        cap = cv2.VideoCapture(str(INPUT_PATH))
        if not cap.isOpened():
            cap.release(); raise RuntimeError('Cannot open video')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 0
            print('Unknown source FPS; timestamps unavailable, output video uses 30 FPS.')
        def frames():
            i = 0
            while True:
                ok, frame = cap.read()
                if not ok: break
                yield i, i/fps if fps else None, INPUT_PATH.name, frame
                i += 1
    total = 0
    warned = False
    try:
        with (OUTPUT_DIR / 'marker_poses.csv').open('w', newline='') as f:
            log = csv.writer(f)
            log.writerow(['frame','time_s','source','marker_id','rx_rad','ry_rad','rz_rad','tx_mm','ty_mm','tz_mm','reprojection_rms_px'])
            for i, time_s, source, frame in frames():
                height, width = frame.shape[:2]
                if CALIBRATION_SIZE is not None and (width,height) != tuple(CALIBRATION_SIZE):
                    raise ValueError(f'Input size {(width,height)} differs from calibration {CALIBRATION_SIZE}. Use matching calibration or explicitly rescale intrinsics for a known resize.')
                if CALIBRATION_SIZE is None and not warned:
                    print(f'Input size: {width} x {height}. Verify calibration matches resolution and camera mode.')
                    warned = True
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                corners, ids, rejected = detector.detectMarkers(gray)
                annotated = frame.copy()
                if ids is not None:
                    cv2.aruco.drawDetectedMarkers(annotated, corners, ids)
                    for marker_corners, marker_id in zip(corners, ids.ravel()):
                        points = marker_corners.reshape(4,2).astype(np.float64)
                        ok, rvec, tvec = cv2.solvePnP(object_points, points, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                        if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all() or tvec[2,0] <= 0:
                            continue
                        projected, _ = cv2.projectPoints(object_points, rvec, tvec, K, D)
                        rms = np.sqrt(np.mean(np.sum((projected.reshape(4,2)-points)**2, axis=1)))
                        cv2.drawFrameAxes(annotated, K, D, rvec, tvec, AXIS_LENGTH_MM, 3)
                        log.writerow([i,time_s,source,int(marker_id),*rvec.ravel(),*tvec.ravel(),float(rms)])
                        total += 1
                count = 0 if ids is None else len(ids)
                cv2.putText(annotated, f'Frame {i} | Markers: {count}', (12,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
                if image_mode:
                    if not cv2.imwrite(str(OUTPUT_DIR / f'annotated_{i:06d}.png'), annotated):
                        raise IOError('Could not save annotated image')
                else:
                    if i == 0:
                        cv2.imwrite(str(OUTPUT_DIR / 'annotated_first_frame.png'), annotated)
                    if SAVE_VIDEO:
                        if writer is None:
                            writer = cv2.VideoWriter(str(OUTPUT_DIR / 'annotated.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps or 30, (width,height))
                            if not writer.isOpened(): raise RuntimeError('Cannot create output video')
                        writer.write(annotated)
                if SHOW_PREVIEW:
                    cv2.imshow('ArUco detection - Q to stop', annotated)
                    if cv2.waitKey(1) & 0xFF in (ord('q'),27): break
    finally:
        if cap is not None: cap.release()
        if writer is not None: writer.release()
        if SHOW_PREVIEW: cv2.destroyAllWindows()
    print(f'Saved results to {OUTPUT_DIR}; {total} marker poses.')
    if total == 0: print('No poses found. Check dictionary, marker visibility and calibration.')


if __name__ == '__main__':
    main()
