"""Facial detection, landmark extraction, and semantic region mask generation.

Supports:
1. MediaPipe Tasks FaceLandmarker (478 landmarks incl. irises) when installed + model available.
2. Legacy MediaPipe Solutions FaceMesh (478 landmarks incl. irises) if present.
3. OpenCV Haar cascade fallback (works completely offline without extra downloads).
"""

from __future__ import annotations

import math
import os
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import FaceAnalysis

# Keep terminal portrait output clean by quieting verbose MediaPipe/LiteRT info logs.
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "portrait_ascii_mpl"))

# Lazily cached MediaPipe FaceLandmarker singleton (huge speed + RAM win on servers!).
_LANDMARKER_LOCK = threading.Lock()
_CACHED_LANDMARKER = None
_CACHED_MODEL_PATH: Optional[str] = None

# MediaPipe 468/478-point landmark index groups
FACE_OVAL_IDX = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]
JAWLINE_IDX = [
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152,
    377, 400, 378, 379, 365, 397, 288, 361, 323, 454,
]
# Viewer's left eye (subject's right eye) & viewer's right eye (subject's left eye)
LEFT_EYE_IDX = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
RIGHT_EYE_IDX = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
LEFT_UPPER_LID_IDX = [33, 246, 161, 160, 159, 158, 157, 173, 133]
RIGHT_UPPER_LID_IDX = [362, 398, 384, 385, 386, 387, 388, 466, 263]
LEFT_LOWER_LID_IDX = [33, 7, 163, 144, 145, 153, 154, 155, 133]
RIGHT_LOWER_LID_IDX = [362, 382, 381, 380, 374, 373, 390, 249, 263]
LEFT_IRIS_IDX = [468, 469, 470, 471, 472]
RIGHT_IRIS_IDX = [473, 474, 475, 476, 477]

LEFT_BROW_IDX = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
RIGHT_BROW_IDX = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]

NOSE_BRIDGE_IDX = [6, 197, 195, 5, 4]
NOSE_CONTOUR_IDX = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 129, 358, 48, 278]
NOSE_POLY_IDX = [193, 168, 417, 412, 351, 399, 456, 358, 327, 2, 98, 129, 236, 174, 122, 188]
LIPS_OUTER_IDX = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
    375, 321, 405, 314, 17, 84, 181, 91, 146,
]
LIPS_INNER_IDX = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]

LEFT_CHEEK_IDX = [116, 123, 147, 187, 207, 205, 36, 101, 118, 117]
RIGHT_CHEEK_IDX = [345, 352, 376, 411, 427, 425, 266, 330, 347, 346]
FOREHEAD_IDX = [10, 338, 297, 332, 284, 293, 334, 296, 336, 9, 107, 66, 105, 63, 54, 103, 67, 109]


class FaceDetectionError(RuntimeError):
    """Raised when no face can be detected and fallback is disabled."""


def _find_landmarker_model() -> Optional[Path]:
    """Locate the MediaPipe face_landmarker.task model file if downloaded."""
    candidates = [
        Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task",
        Path.cwd() / "models" / "face_landmarker.task",
    ]
    for path in candidates:
        if path.is_file() and path.stat().st_size > 100_000:
            return path
    return None


def _soft_poly_mask(
    h: int,
    w: int,
    pts: np.ndarray,
    dilate_px: int = 0,
    blur_sigma: float = 0.0,
) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.float32)
    if pts is None or len(pts) < 3:
        return mask
    poly = np.round(pts).astype(np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [poly], 1.0)
    if dilate_px > 0:
        k = max(3, dilate_px * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.dilate(mask, kernel, iterations=1)
    if blur_sigma > 0.2:
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=blur_sigma)
    return np.clip(mask, 0.0, 1.0)


def _soft_polyline_mask(
    h: int,
    w: int,
    pts: np.ndarray,
    thickness: int = 2,
    blur_sigma: float = 0.0,
) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.float32)
    if pts is None or len(pts) < 2:
        return mask
    poly = np.round(pts).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(mask, [poly], isClosed=False, color=1.0, thickness=max(1, thickness))
    if blur_sigma > 0.2:
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=blur_sigma)
    return np.clip(mask, 0.0, 1.0)


def _estimate_hair_mask(
    rgb: np.ndarray,
    face_oval: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> np.ndarray:
    """Estimate a soft head/hair mask around the face oval."""
    h, w = rgb.shape[:2]
    bx, by, bw, bh = bbox
    cx = bx + bw * 0.5
    cy = by + bh * 0.36
    # Broad elliptical head+hair prior region.
    prior = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(
        prior,
        (int(round(cx)), int(round(cy))),
        (int(round(bw * 0.86)), int(round(bh * 0.92))),
        0,
        0,
        360,
        1.0,
        -1,
    )
    prior = cv2.GaussianBlur(prior, (0, 0), sigmaX=max(4.0, bw * 0.06))
    # Combine with color distance from corner background estimate.
    corners = np.concatenate(
        [
            rgb[: max(8, h // 16), : max(8, w // 12)].reshape(-1, 3),
            rgb[: max(8, h // 16), -max(8, w // 12) :].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    bg_med = np.median(corners, axis=0)
    dist = np.linalg.norm(rgb.astype(np.float32) - bg_med, axis=2) / 255.0
    fg = np.clip((dist - 0.12) / 0.22, 0.0, 1.0)
    hair = np.clip(prior * fg * (1.0 - face_oval * 0.85), 0.0, 1.0)
    return cv2.GaussianBlur(hair, (0, 0), sigmaX=max(2.0, bw * 0.02))


def _build_masks_from_landmarks(
    rgb: np.ndarray,
    pts: np.ndarray,
    has_iris: bool,
) -> Tuple[Dict[str, np.ndarray], Tuple[int, int, int, int], Tuple[float, float], Tuple[float, float]]:
    """Generate clean, feathered semantic masks from 468/478 MediaPipe landmarks."""
    h, w = rgb.shape[:2]

    oval_pts = pts[FACE_OVAL_IDX]
    x_min = float(np.clip(np.min(oval_pts[:, 0]), 0, w - 1))
    x_max = float(np.clip(np.max(oval_pts[:, 0]), 0, w - 1))
    y_min = float(np.clip(np.min(oval_pts[:, 1]), 0, h - 1))
    y_max = float(np.clip(np.max(oval_pts[:, 1]), 0, h - 1))
    bw = max(16.0, x_max - x_min)
    bh = max(16.0, y_max - y_min)
    bbox = (int(round(x_min)), int(round(y_min)), int(round(bw)), int(round(bh)))

    left_eye_pts = pts[LEFT_EYE_IDX]
    right_eye_pts = pts[RIGHT_EYE_IDX]
    if has_iris and pts.shape[0] >= 478:
        left_center = tuple(float(v) for v in pts[468])
        right_center = tuple(float(v) for v in pts[473])
        left_iris_r = float(np.mean(np.linalg.norm(pts[469:473] - pts[468], axis=1)))
        right_iris_r = float(np.mean(np.linalg.norm(pts[474:478] - pts[473], axis=1)))
    else:
        left_center = tuple(float(v) for v in np.mean(left_eye_pts, axis=0))
        right_center = tuple(float(v) for v in np.mean(right_eye_pts, axis=0))
        left_iris_r = max(2.0, float(np.linalg.norm(pts[133] - pts[33])) * 0.19)
        right_iris_r = max(2.0, float(np.linalg.norm(pts[263] - pts[362])) * 0.19)

    eye_blur = max(1.2, bw * 0.008)
    lid_thick = max(2, int(round(bw * 0.014)))

    face_oval = _soft_poly_mask(h, w, oval_pts, dilate_px=max(2, int(bw * 0.015)), blur_sigma=max(3.0, bw * 0.03))
    left_eye = _soft_poly_mask(h, w, left_eye_pts, dilate_px=max(1, int(bw * 0.008)), blur_sigma=eye_blur)
    right_eye = _soft_poly_mask(h, w, right_eye_pts, dilate_px=max(1, int(bw * 0.008)), blur_sigma=eye_blur)
    eye_aperture_left = _soft_poly_mask(h, w, left_eye_pts, dilate_px=0, blur_sigma=0.6)
    eye_aperture_right = _soft_poly_mask(h, w, right_eye_pts, dilate_px=0, blur_sigma=0.6)

    # Iris and pupil masks
    left_iris = np.zeros((h, w), dtype=np.float32)
    right_iris = np.zeros((h, w), dtype=np.float32)
    left_pupil = np.zeros((h, w), dtype=np.float32)
    right_pupil = np.zeros((h, w), dtype=np.float32)
    cv2.circle(left_iris, (int(round(left_center[0])), int(round(left_center[1]))), max(2, int(round(left_iris_r))), 1.0, -1)
    cv2.circle(right_iris, (int(round(right_center[0])), int(round(right_center[1]))), max(2, int(round(right_iris_r))), 1.0, -1)
    cv2.circle(left_pupil, (int(round(left_center[0])), int(round(left_center[1]))), max(1, int(round(left_iris_r * 0.44))), 1.0, -1)
    cv2.circle(right_pupil, (int(round(right_center[0])), int(round(right_center[1]))), max(1, int(round(right_iris_r * 0.44))), 1.0, -1)
    left_iris = np.clip(cv2.GaussianBlur(left_iris, (0, 0), 0.9) * eye_aperture_left, 0.0, 1.0)
    right_iris = np.clip(cv2.GaussianBlur(right_iris, (0, 0), 0.9) * eye_aperture_right, 0.0, 1.0)
    left_pupil = np.clip(cv2.GaussianBlur(left_pupil, (0, 0), 0.6) * eye_aperture_left, 0.0, 1.0)
    right_pupil = np.clip(cv2.GaussianBlur(right_pupil, (0, 0), 0.6) * eye_aperture_right, 0.0, 1.0)

    # Upper & lower eyelids
    left_upper_lid = _soft_polyline_mask(h, w, pts[LEFT_UPPER_LID_IDX], thickness=lid_thick, blur_sigma=max(0.8, bw * 0.005))
    right_upper_lid = _soft_polyline_mask(h, w, pts[RIGHT_UPPER_LID_IDX], thickness=lid_thick, blur_sigma=max(0.8, bw * 0.005))
    left_lower_lid = _soft_polyline_mask(h, w, pts[LEFT_LOWER_LID_IDX], thickness=max(1, lid_thick - 1), blur_sigma=max(0.8, bw * 0.005))
    right_lower_lid = _soft_polyline_mask(h, w, pts[RIGHT_LOWER_LID_IDX], thickness=max(1, lid_thick - 1), blur_sigma=max(0.8, bw * 0.005))

    # Gentle socket guard around each eye to prevent dark hollow circles
    left_socket = _soft_poly_mask(h, w, left_eye_pts, dilate_px=max(4, int(bw * 0.048)), blur_sigma=max(4.0, bw * 0.032))
    right_socket = _soft_poly_mask(h, w, right_eye_pts, dilate_px=max(4, int(bw * 0.048)), blur_sigma=max(4.0, bw * 0.032))
    eye_sockets = np.clip(np.maximum(left_socket, right_socket) * (1.0 - np.maximum(eye_aperture_left, eye_aperture_right) * 0.75), 0.0, 1.0)

    # Eyebrows
    brow_blur = max(1.4, bw * 0.01)
    left_brow = _soft_poly_mask(h, w, pts[LEFT_BROW_IDX], dilate_px=max(2, int(bw * 0.01)), blur_sigma=brow_blur)
    right_brow = _soft_poly_mask(h, w, pts[RIGHT_BROW_IDX], dilate_px=max(2, int(bw * 0.01)), blur_sigma=brow_blur)

    # Inter-eye bridge separator (crucial so eyes never merge!)
    mid_bridge = _soft_polyline_mask(
        h,
        w,
        pts[[168, 6, 197, 195, 5]],
        thickness=max(4, int(round(bw * 0.055))),
        blur_sigma=max(2.5, bw * 0.022),
    )

    nose = _soft_poly_mask(h, w, pts[NOSE_POLY_IDX], dilate_px=max(1, int(bw * 0.01)), blur_sigma=max(2.0, bw * 0.016))
    nose_contour = _soft_polyline_mask(h, w, pts[[129, 98, 2, 327, 358]], thickness=max(2, int(bw * 0.013)), blur_sigma=max(1.0, bw * 0.008))

    lips = _soft_poly_mask(h, w, pts[LIPS_OUTER_IDX], dilate_px=max(1, int(bw * 0.008)), blur_sigma=max(1.4, bw * 0.01))
    lip_line = _soft_polyline_mask(h, w, pts[[61, 185, 78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 291]], thickness=max(1, int(bw * 0.01)), blur_sigma=max(0.7, bw * 0.005))

    jawline = _soft_polyline_mask(h, w, pts[JAWLINE_IDX], thickness=max(3, int(round(bw * 0.022))), blur_sigma=max(1.8, bw * 0.014))
    skin_smooth = np.clip(
        _soft_poly_mask(h, w, pts[LEFT_CHEEK_IDX], dilate_px=max(3, int(bw * 0.025)), blur_sigma=max(4.0, bw * 0.04))
        + _soft_poly_mask(h, w, pts[RIGHT_CHEEK_IDX], dilate_px=max(3, int(bw * 0.025)), blur_sigma=max(4.0, bw * 0.04))
        + _soft_poly_mask(h, w, pts[FOREHEAD_IDX], dilate_px=max(2, int(bw * 0.018)), blur_sigma=max(4.0, bw * 0.035)),
        0.0,
        1.0,
    )
    # Remove eyes/brows/lips from skin smoothing mask so features stay crisp.
    skin_smooth = np.clip(
        skin_smooth * (1.0 - np.maximum.reduce([left_eye, right_eye, left_brow, right_brow, lips])),
        0.0,
        1.0,
    )

    hair = _estimate_hair_mask(rgb, face_oval, bbox)

    masks = {
        "face_oval": face_oval,
        "left_eye": left_eye,
        "right_eye": right_eye,
        "eye_aperture_left": eye_aperture_left,
        "eye_aperture_right": eye_aperture_right,
        "left_iris": left_iris,
        "right_iris": right_iris,
        "left_pupil": left_pupil,
        "right_pupil": right_pupil,
        "left_upper_lid": left_upper_lid,
        "right_upper_lid": right_upper_lid,
        "left_lower_lid": left_lower_lid,
        "right_lower_lid": right_lower_lid,
        "eye_sockets": eye_sockets,
        "left_brow": left_brow,
        "right_brow": right_brow,
        "nose_bridge": mid_bridge,
        "nose": nose,
        "nose_contour": nose_contour,
        "lips": lips,
        "lip_line": lip_line,
        "jawline": jawline,
        "skin_smooth": skin_smooth,
        "hair": hair,
    }
    return masks, bbox, left_center, right_center


def _get_cached_landmarker(model_path: Path):
    """Return a lazily initialized thread-safe MediaPipe FaceLandmarker singleton."""
    global _CACHED_LANDMARKER, _CACHED_MODEL_PATH
    model_str = str(model_path)
    if _CACHED_LANDMARKER is not None and _CACHED_MODEL_PATH == model_str:
        return _CACHED_LANDMARKER
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_str),
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=4,
        min_face_detection_confidence=0.45,
        min_face_presence_confidence=0.45,
    )
    _CACHED_LANDMARKER = vision.FaceLandmarker.create_from_options(options)
    _CACHED_MODEL_PATH = model_str
    return _CACHED_LANDMARKER


def _try_mediapipe_tasks(rgb: np.ndarray) -> Optional[FaceAnalysis]:
    model_path = _find_landmarker_model()
    if model_path is None:
        return None
    try:
        import mediapipe as mp
    except (ImportError, OSError):
        return None

    h, w = rgb.shape[:2]
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    with _LANDMARKER_LOCK:
        try:
            detector = _get_cached_landmarker(model_path)
            result = detector.detect(mp_img)
        except (OSError, RuntimeError, ValueError):
            return None

    if not result.face_landmarks:
        return None

    # Choose the most prominent (largest area, slightly preferring centered) face.
    best_idx = 0
    best_score = -1.0
    for idx, lm_list in enumerate(result.face_landmarks):
        xs = [lm.x for lm in lm_list]
        ys = [lm.y for lm in lm_list]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        cx = 0.5 * (max(xs) + min(xs))
        cy = 0.5 * (max(ys) + min(ys))
        center_bonus = 1.0 - 0.35 * math.hypot(cx - 0.5, cy - 0.5)
        score = area * center_bonus
        if score > best_score:
            best_score = score
            best_idx = idx

    chosen = result.face_landmarks[best_idx]
    pts = np.array([[lm.x * w, lm.y * h] for lm in chosen], dtype=np.float32)
    has_iris = pts.shape[0] >= 478
    masks, bbox, l_eye, r_eye = _build_masks_from_landmarks(rgb, pts, has_iris)
    inter_eye = float(math.hypot(r_eye[0] - l_eye[0], r_eye[1] - l_eye[1]))
    roll_deg = float(math.degrees(math.atan2(r_eye[1] - l_eye[1], r_eye[0] - l_eye[0])))
    warnings: List[str] = []
    if len(result.face_landmarks) > 1:
        warnings.append(
            f"Detected {len(result.face_landmarks)} faces; focused on the primary centered face."
        )
    face_area_ratio = float(bbox[2] * bbox[3]) / float(w * h)
    if face_area_ratio < 0.04:
        warnings.append("Detected face is relatively small in the frame; auto-cropping applied.")
    return FaceAnalysis(
        detected=True,
        backend="mediapipe_tasks",
        face_count=len(result.face_landmarks),
        bbox=bbox,
        roll_angle_deg=roll_deg,
        landmarks=pts,
        has_iris_landmarks=has_iris,
        left_eye_center=l_eye,
        right_eye_center=r_eye,
        inter_eye_distance=inter_eye,
        eye_region_ratio=inter_eye / max(float(bbox[2]), 1.0),
        face_area_ratio=face_area_ratio,
        region_masks=masks,
        warnings=warnings,
    )


def _try_mediapipe_solutions(rgb: np.ndarray) -> Optional[FaceAnalysis]:
    try:
        import mediapipe as mp
    except (ImportError, OSError):
        return None
    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_mesh"):
        return None

    h, w = rgb.shape[:2]
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=4,
        refine_landmarks=True,
        min_detection_confidence=0.45,
    ) as mesh:
        result = mesh.process(rgb)

    if not result.multi_face_landmarks:
        return None

    best_idx = 0
    best_score = -1.0
    for idx, lm_obj in enumerate(result.multi_face_landmarks):
        xs = [lm.x for lm in lm_obj.landmark]
        ys = [lm.y for lm in lm_obj.landmark]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        cx = 0.5 * (max(xs) + min(xs))
        cy = 0.5 * (max(ys) + min(ys))
        score = area * (1.0 - 0.35 * math.hypot(cx - 0.5, cy - 0.5))
        if score > best_score:
            best_score = score
            best_idx = idx

    lm_list = result.multi_face_landmarks[best_idx].landmark
    pts = np.array([[lm.x * w, lm.y * h] for lm in lm_list], dtype=np.float32)
    has_iris = pts.shape[0] >= 478
    masks, bbox, l_eye, r_eye = _build_masks_from_landmarks(rgb, pts, has_iris)
    inter_eye = float(math.hypot(r_eye[0] - l_eye[0], r_eye[1] - l_eye[1]))
    roll_deg = float(math.degrees(math.atan2(r_eye[1] - l_eye[1], r_eye[0] - l_eye[0])))
    warnings: List[str] = []
    if len(result.multi_face_landmarks) > 1:
        warnings.append(
            f"Detected {len(result.multi_face_landmarks)} faces; focused on the primary centered face."
        )
    return FaceAnalysis(
        detected=True,
        backend="mediapipe_mesh",
        face_count=len(result.multi_face_landmarks),
        bbox=bbox,
        roll_angle_deg=roll_deg,
        landmarks=pts,
        has_iris_landmarks=has_iris,
        left_eye_center=l_eye,
        right_eye_center=r_eye,
        inter_eye_distance=inter_eye,
        eye_region_ratio=inter_eye / max(float(bbox[2]), 1.0),
        face_area_ratio=float(bbox[2] * bbox[3]) / float(w * h),
        region_masks=masks,
        warnings=warnings,
    )


def _try_opencv_haar(rgb: np.ndarray) -> Optional[FaceAnalysis]:
    """Offline fallback using OpenCV Haar cascades + geometric proportions."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    eye_path = Path(cv2.data.haarcascades) / "haarcascade_eye.xml"
    if not cascade_path.exists():
        return None

    face_cascade = cv2.CascadeClassifier(str(cascade_path))
    faces = face_cascade.detectMultiScale(
        cv2.equalizeHist(gray),
        scaleFactor=1.08,
        minNeighbors=5,
        minSize=(max(40, w // 12), max(40, h // 12)),
    )
    if len(faces) == 0:
        return None

    # Largest centered face.
    best = max(faces, key=lambda f: f[2] * f[3])
    bx, by, bw, bh = [int(v) for v in best]

    # Try locating eyes inside upper half of face box.
    l_eye = (bx + bw * 0.32, by + bh * 0.38)
    r_eye = (bx + bw * 0.68, by + bh * 0.38)
    if eye_path.exists():
        eye_cascade = cv2.CascadeClassifier(str(eye_path))
        roi = gray[by : by + int(bh * 0.62), bx : bx + bw]
        eyes = eye_cascade.detectMultiScale(roi, scaleFactor=1.08, minNeighbors=5, minSize=(int(bw * 0.12), int(bh * 0.08)))
        if len(eyes) >= 2:
            centers = sorted(
                [(bx + ex + ew * 0.5, by + ey + eh * 0.5) for (ex, ey, ew, eh) in eyes],
                key=lambda p: p[0],
            )
            # Pick leftmost and rightmost valid eye candidates
            l_eye = centers[0]
            r_eye = centers[-1]

    # Build soft ellipse-based masks matching natural facial proportions.
    def _ellipse_mask(cx: float, cy: float, rx: float, ry: float, blur: float) -> np.ndarray:
        m = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(m, (int(cx), int(cy)), (max(2, int(rx)), max(2, int(ry))), 0, 0, 360, 1.0, -1)
        return np.clip(cv2.GaussianBlur(m, (0, 0), sigmaX=max(1.0, blur)), 0.0, 1.0)

    face_oval = _ellipse_mask(bx + bw * 0.5, by + bh * 0.50, bw * 0.44, bh * 0.54, bw * 0.04)
    eye_rx, eye_ry = bw * 0.11, bh * 0.055
    left_eye = _ellipse_mask(l_eye[0], l_eye[1], eye_rx, eye_ry, bw * 0.012)
    right_eye = _ellipse_mask(r_eye[0], r_eye[1], eye_rx, eye_ry, bw * 0.012)
    eye_ap_l = _ellipse_mask(l_eye[0], l_eye[1], eye_rx * 0.85, eye_ry * 0.72, 0.8)
    eye_ap_r = _ellipse_mask(r_eye[0], r_eye[1], eye_rx * 0.85, eye_ry * 0.72, 0.8)
    left_iris = _ellipse_mask(l_eye[0], l_eye[1], eye_rx * 0.36, eye_ry * 0.58, 0.8)
    right_iris = _ellipse_mask(r_eye[0], r_eye[1], eye_rx * 0.36, eye_ry * 0.58, 0.8)
    left_pupil = _ellipse_mask(l_eye[0], l_eye[1], eye_rx * 0.16, eye_ry * 0.28, 0.6)
    right_pupil = _ellipse_mask(r_eye[0], r_eye[1], eye_rx * 0.16, eye_ry * 0.28, 0.6)
    left_brow = _ellipse_mask(l_eye[0], l_eye[1] - bh * 0.095, eye_rx * 1.15, bh * 0.032, bw * 0.015)
    right_brow = _ellipse_mask(r_eye[0], r_eye[1] - bh * 0.095, eye_rx * 1.15, bh * 0.032, bw * 0.015)
    eye_sockets = np.clip(
        np.maximum(
            _ellipse_mask(l_eye[0], l_eye[1], eye_rx * 1.45, eye_ry * 1.85, bw * 0.035),
            _ellipse_mask(r_eye[0], r_eye[1], eye_rx * 1.45, eye_ry * 1.85, bw * 0.035),
        )
        * (1.0 - np.maximum(eye_ap_l, eye_ap_r) * 0.7),
        0.0,
        1.0,
    )
    nose_bridge = _ellipse_mask(0.5 * (l_eye[0] + r_eye[0]), 0.5 * (l_eye[1] + r_eye[1]) + bh * 0.03, bw * 0.06, bh * 0.11, bw * 0.025)
    nose = _ellipse_mask(bx + bw * 0.5, by + bh * 0.58, bw * 0.13, bh * 0.14, bw * 0.025)
    lips = _ellipse_mask(bx + bw * 0.5, by + bh * 0.78, bw * 0.17, bh * 0.065, bw * 0.02)
    hair = _estimate_hair_mask(rgb, face_oval, (bx, by, bw, bh))

    inter_eye = float(math.hypot(r_eye[0] - l_eye[0], r_eye[1] - l_eye[1]))
    roll_deg = float(math.degrees(math.atan2(r_eye[1] - l_eye[1], r_eye[0] - l_eye[0])))
    warnings = [
        "Using OpenCV Haar fallback (coarse landmarks). Install MediaPipe + face_landmarker.task for iris-level eye accuracy."
    ]
    if len(faces) > 1:
        warnings.append(f"Detected {len(faces)} faces; focused on the largest face.")

    return FaceAnalysis(
        detected=True,
        backend="opencv_haar",
        face_count=len(faces),
        bbox=(bx, by, bw, bh),
        roll_angle_deg=roll_deg,
        landmarks=None,
        has_iris_landmarks=False,
        left_eye_center=l_eye,
        right_eye_center=r_eye,
        inter_eye_distance=inter_eye,
        eye_region_ratio=inter_eye / max(float(bw), 1.0),
        face_area_ratio=float(bw * bh) / float(w * h),
        region_masks={
            "face_oval": face_oval,
            "left_eye": left_eye,
            "right_eye": right_eye,
            "eye_aperture_left": eye_ap_l,
            "eye_aperture_right": eye_ap_r,
            "left_iris": left_iris,
            "right_iris": right_iris,
            "left_pupil": left_pupil,
            "right_pupil": right_pupil,
            "left_upper_lid": np.zeros((h, w), dtype=np.float32),
            "right_upper_lid": np.zeros((h, w), dtype=np.float32),
            "left_lower_lid": np.zeros((h, w), dtype=np.float32),
            "right_lower_lid": np.zeros((h, w), dtype=np.float32),
            "eye_sockets": eye_sockets,
            "left_brow": left_brow,
            "right_brow": right_brow,
            "nose_bridge": nose_bridge,
            "nose": nose,
            "nose_contour": np.zeros((h, w), dtype=np.float32),
            "lips": lips,
            "lip_line": np.zeros((h, w), dtype=np.float32),
            "jawline": np.zeros((h, w), dtype=np.float32),
            "skin_smooth": np.clip(face_oval * (1.0 - np.maximum.reduce([left_eye, right_eye, left_brow, right_brow, lips])), 0.0, 1.0),
            "hair": hair,
        },
        warnings=warnings,
    )


def detect_face(rgb: np.ndarray, allow_no_face_fallback: bool = False) -> FaceAnalysis:
    """Detect the primary face and semantic masks using the best available backend."""
    for detector in (_try_mediapipe_tasks, _try_mediapipe_solutions, _try_opencv_haar):
        analysis = detector(rgb)
        if analysis is not None:
            return analysis

    if not allow_no_face_fallback:
        raise FaceDetectionError(
            "No human face could be detected in the image. "
            "Try a clearer, well-lit, front-facing portrait, or pass --allow-no-face-fallback."
        )

    h, w = rgb.shape[:2]
    return FaceAnalysis(
        detected=False,
        backend="none",
        face_count=0,
        bbox=(0, 0, w, h),
        roll_angle_deg=0.0,
        warnings=["No face detected; proceeding with full-image portrait rendering."],
    )


def crop_masks(
    masks: Dict[str, np.ndarray],
    crop_box: Tuple[int, int, int, int],
) -> Dict[str, np.ndarray]:
    """Slice all semantic masks using the portrait crop box."""
    x1, y1, x2, y2 = crop_box
    return {name: m[y1:y2, x1:x2] for name, m in masks.items()}
