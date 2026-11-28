"""Shared camera-calibration loader for ME 566 Homework 2.

Requires camera_calibration.npz next to the Homework 2 scripts. Images must
have been captured with the SAME camera/lens/focus configuration.
"""
from pathlib import Path
import hashlib
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
CALIBRATION_PATH = ROOT / "camera_calibration.npz"
_MAP_CACHE = {}


def calibration_fingerprint():
    if not CALIBRATION_PATH.is_file():
        raise FileNotFoundError(f"Missing camera calibration file: {CALIBRATION_PATH}")
    return hashlib.sha256(CALIBRATION_PATH.read_bytes()).hexdigest()


def _get_key(data, choices):
    for name in choices:
        if name in data.files:
            return np.asarray(data[name])
    return None


def _parameters():
    if not CALIBRATION_PATH.is_file():
        raise FileNotFoundError(f"Missing {CALIBRATION_PATH}. Place it beside the Python programs.")
    with np.load(CALIBRATION_PATH, allow_pickle=False) as data:
        K = _get_key(data, ('camera_matrix', 'mtx', 'K', 'intrinsic_matrix'))
        D = _get_key(data, ('distortion_coefficients', 'dist_coeff', 'dist_coeffs', 'dist', 'D'))
        width = _get_key(data, ('image_width', 'width'))
        height = _get_key(data, ('image_height', 'height'))
        if K is None or D is None:
            raise KeyError(f"Calibration file needs camera_matrix and distortion_coefficients; found {data.files}")
        K = np.asarray(K, dtype=np.float64)
        D = np.asarray(D, dtype=np.float64).reshape(-1)
        if K.shape != (3, 3) or D.size not in (4, 5, 8, 12, 14):
            raise ValueError(f"Unexpected calibration dimensions: K={K.shape}, D={D.shape}")
        if not np.isfinite(K).all() or not np.isfinite(D).all() or K[0,0] <= 0 or K[1,1] <= 0:
            raise ValueError("Calibration contains invalid camera parameters")
        if (width is None) != (height is None):
            raise ValueError("Calibration needs both image_width and image_height to scale correctly")
        source_size = None if width is None else (int(width.item()), int(height.item()))
        return K, D, source_size


def undistort(image):
    """Undistort grayscale or color image; keep image width/height unchanged.

    OpenCV's alpha=0 new camera matrix avoids black-border artifacts while
    retaining the same output dimensions. Coordinates in all downstream
    programs therefore refer to the undistorted image.
    """
    h, w = image.shape[:2]
    if (w, h) not in _MAP_CACHE:
        K, D, original_size = _parameters()
        if original_size is None:
            # Without the calibration image dimensions, scaling is unsafe.
            # This is fine if the source calibration was performed at this size,
            # but cannot be independently verified.
            print(f"WARNING: calibration file lacks image_width/image_height; assuming calibration size {(w, h)}")
        else:
            cw, ch = original_size
            if cw <= 0 or ch <= 0:
                raise ValueError("Invalid calibration image dimensions")
            if abs(w / h - cw / ch) > 0.01:
                raise ValueError(
                    f"Image {(w,h)} has a different aspect ratio from calibration {(cw,ch)}. "
                    "Cropping changes principal-point coordinates; recalibrate or use uncropped images.")
            K = K.copy()
            K[0,0] *= w / cw
            K[0,2] *= w / cw
            K[1,1] *= h / ch
            K[1,2] *= h / ch
            if (w, h) != (cw, ch):
                print(f"Scaling calibration intrinsics from {(cw,ch)} to {(w,h)}")
        new_K, roi = cv2.getOptimalNewCameraMatrix(K, D, (w,h), alpha=0, newImgSize=(w,h))
        map1, map2 = cv2.initUndistortRectifyMap(K, D, None, new_K, (w,h), cv2.CV_32FC1)
        _MAP_CACHE[(w,h)] = (map1, map2)
        print(f"Camera calibration loaded from {CALIBRATION_PATH.name}; undistorting {(w,h)} images")
    m1, m2 = _MAP_CACHE[(w,h)]
    return cv2.remap(image, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
