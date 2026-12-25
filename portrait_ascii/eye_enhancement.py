"""Dedicated Eye & Eyebrow Detail Enhancement Stage (Highest Priority).

Goals:
- Preserve exact eyelid shape, lash line, eye slant, and spacing.
- Retain iris ring, pupil contrast, and bright corneal catchlights so eyes look
  alive, warm, and romantic (never generic dark spots or hollow sockets).
- Protect the bright nasal bridge so the two eyes never merge into one dark patch.
- Preserve natural eyebrow arch curvature softly without thick harsh bars.
"""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np

from .config import RenderConfig


def _lift_eye_catchlights(lum: np.ndarray, iris_mask: np.ndarray, strength: float) -> np.ndarray:
    """Gently brighten true corneal specular highlights inside the iris."""
    if np.max(iris_mask) < 0.2:
        return lum
    vals = lum[iris_mask > 0.35]
    if vals.size < 6:
        return lum
    # Identify true tiny catchlight sparkles (top percentile within iris).
    thr = max(float(np.percentile(vals, 90)), float(np.median(vals)) + 0.14)
    spark = np.clip((lum - thr) / 0.18, 0.0, 1.0) * (iris_mask > 0.25).astype(np.float32)
    if np.max(spark) > 0.05:
        lum = np.clip(lum + spark * (0.20 * strength), 0.0, 0.99)
    return lum


def _shape_single_eye(
    lum: np.ndarray,
    aperture: np.ndarray,
    iris: np.ndarray,
    pupil: np.ndarray,
    upper_lid: np.ndarray,
    lower_lid: np.ndarray,
    strength: float,
) -> np.ndarray:
    """Sculpt one eye softly for maximum resemblance and gentle expressiveness."""
    if np.max(aperture) < 0.15:
        return lum

    out = lum.copy()
    ap_bool = aperture > 0.25
    if np.count_nonzero(ap_bool) < 8:
        return out

    # 1. Gently brighten sclera (whites of the eyes outside iris) so iris pops naturally.
    sclera = np.clip(aperture * (1.0 - np.clip(iris * 1.15, 0.0, 1.0)), 0.0, 1.0)
    out = out + sclera * (0.11 * strength) * np.clip(0.88 - out, 0.0, 1.0)

    # 2. Delicate iris ring vs pupil differentiation (keeps eyes luminous, not black dots).
    iris_ring = np.clip(iris * (1.0 - pupil), 0.0, 1.0)
    # Soft local contrast inside the eye aperture.
    blurred_eye = cv2.GaussianBlur(out, (0, 0), sigmaX=1.6)
    detail = out - blurred_eye
    out = out + detail * aperture * (0.55 * strength)

    # Deepen pupil center modestly and preserve mid-tone richness in iris ring.
    out = out - pupil * (0.10 * strength)
    out = out - iris_ring * (0.04 * strength)

    # 3. Preserve corneal catchlights (gives warmth, life, and romantic sparkle!).
    out = _lift_eye_catchlights(out, iris, strength)

    # 4. Crisp yet gentle upper eyelid / lash curve (defines exact eye shape & slant).
    if np.max(upper_lid) > 0.1:
        lid_grad = cv2.GaussianBlur(out, (0, 0), sigmaX=1.2)
        lid_dark = np.clip(lid_grad - out + 0.05, 0.0, 0.25)
        out = out - upper_lid * (0.08 * strength + 0.32 * lid_dark * strength)

    # 5. Whisper-soft lower eyelid crease so bottom eye contour stays recognizable.
    if np.max(lower_lid) > 0.1:
        out = out - lower_lid * (0.032 * strength)

    # 6. Safety floor inside eye aperture: avoid completely crushed black blobs.
    min_ap = 0.09
    out = np.where(ap_bool, np.maximum(out, min_ap), out)
    return np.clip(out, 0.0, 1.0)


def enhance_eye_and_facial_details(
    lum: np.ndarray,
    masks: Dict[str, np.ndarray],
    config: RenderConfig,
) -> np.ndarray:
    """Apply dedicated landmark-guided eye, eyebrow, nose, and lip enhancements.

    Strictly preserves natural facial proportions and spacing while enhancing
    recognizability and keeping the overall expression soft and romantic.
    """
    strength = float(np.clip(config.eye_enhance, 0.0, 2.2))
    if strength < 0.01 or not masks:
        return lum

    out = lum.copy()

    # 1. Softly lift harsh eye-socket shadows so eyes never look sunken/scary.
    sockets = masks.get("eye_sockets")
    if sockets is not None and np.max(sockets) > 0.05:
        dark_socket = np.clip(0.56 - out, 0.0, 0.45)
        out = out + sockets * dark_socket * (0.26 * min(strength, 1.6))

    # 2. Protect and gently brighten the nasal bridge between the two eyes so
    #    both eyes remain cleanly separated with exact original spacing.
    bridge = masks.get("nose_bridge")
    if bridge is not None and np.max(bridge) > 0.05:
        bridge_vals = out[bridge > 0.3]
        if bridge_vals.size > 0:
            bridge_lift = np.clip(0.68 - out, 0.0, 0.25)
            out = out + bridge * bridge_lift * (0.24 * min(strength, 1.6))

    # 3. Shape left & right eyes independently (iris, pupil, catchlight, lids).
    for side in ("left", "right"):
        ap = masks.get(f"eye_aperture_{side}")
        if ap is None:
            continue
        out = _shape_single_eye(
            out,
            aperture=ap,
            iris=masks.get(f"{side}_iris", np.zeros_like(out)),
            pupil=masks.get(f"{side}_pupil", np.zeros_like(out)),
            upper_lid=masks.get(f"{side}_upper_lid", np.zeros_like(out)),
            lower_lid=masks.get(f"{side}_lower_lid", np.zeros_like(out)),
            strength=strength,
        )

    # 4. Gentle eyebrow sculpting: micro-contrast preserves natural hair arch
    #    without darkening brows into heavy sinister bars.
    for side in ("left", "right"):
        brow = masks.get(f"{side}_brow")
        if brow is None or np.max(brow) < 0.05:
            continue
        brow_blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.8)
        brow_detail = out - brow_blur
        out = out + brow * brow_detail * (0.36 * min(strength, 1.5))
        # Tiny gentle definition along the brow curve while preventing black crush.
        out = out - brow * (0.028 * min(strength, 1.5)) * np.clip(out - 0.18, 0.0, 1.0)

    # 5. Subtle nose wing / nostril contour clarity (never big dark holes!).
    nose_c = masks.get("nose_contour")
    if nose_c is not None and np.max(nose_c) > 0.05:
        nc_blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.5)
        nc_det = out - nc_blur
        out = out + nose_c * nc_det * (0.35 * min(strength, 1.4))

    # 6. Soft lip contour & gentle smile line preservation.
    lips = masks.get("lips")
    lip_line = masks.get("lip_line")
    if lips is not None and np.max(lips) > 0.05:
        l_blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.5)
        l_det = out - l_blur
        out = out + lips * l_det * (0.32 * min(strength, 1.4))
    if lip_line is not None and np.max(lip_line) > 0.05:
        out = out - lip_line * (0.045 * min(strength, 1.4)) * np.clip(out - 0.15, 0.0, 1.0)

    # 7. Subtle jawline definition so the face contour remains softly recognizable.
    jaw = masks.get("jawline")
    if jaw is not None and np.max(jaw) > 0.05:
        j_blur = cv2.GaussianBlur(out, (0, 0), sigmaX=2.2)
        j_det = out - j_blur
        out = out + jaw * j_det * (0.28 * min(strength, 1.3))

    return np.clip(out, 0.0, 1.0).astype(np.float32)
