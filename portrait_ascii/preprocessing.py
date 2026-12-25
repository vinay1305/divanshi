"""Read-only image loading, analysis, smart portrait cropping, and soft tone preprocessing."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import BackgroundPolarity, FaceAnalysis, ImageAnalysis, RenderConfig

SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
}


class UnsupportedImageError(ValueError):
    """Raised when an input image cannot be read or is unsupported."""


def load_image_readonly(path: str | Path) -> Tuple[np.ndarray, str]:
    """Load an image without modifying the source file.

    Returns:
        Tuple of (rgb_uint8_array, original_pillow_mode).
    """
    img_path = Path(path)
    if not img_path.exists():
        raise FileNotFoundError(f"Image file not found: {img_path}")
    if not img_path.is_file():
        raise UnsupportedImageError(f"Path is not a file: {img_path}")

    suffix = img_path.suffix.lower()
    if suffix and suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedImageError(
            f"Unsupported image extension '{suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    try:
        with Image.open(img_path) as raw:
            orig_mode = raw.mode
            img = ImageOps.exif_transpose(raw)
            # Composite transparent portraits onto a soft warm cream background
            # so dark outlines don't merge into harsh black.
            if img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            ):
                rgba = img.convert("RGBA")
                backdrop = Image.new("RGBA", rgba.size, (238, 234, 228, 255))
                img = Image.alpha_composite(backdrop, rgba).convert("RGB")
            elif img.mode == "I;16":
                arr16 = np.asarray(img, dtype=np.float32)
                arr16 = np.clip(arr16 / 257.0, 0, 255).astype(np.uint8)
                img = Image.fromarray(arr16, mode="L").convert("RGB")
            elif img.mode != "RGB":
                img = img.convert("RGB")
            rgb = np.asarray(img, dtype=np.uint8).copy()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UnsupportedImageError(f"Unable to decode image '{img_path}': {exc}") from exc

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise UnsupportedImageError(f"Unexpected image array shape: {rgb.shape}")
    h, w = rgb.shape[:2]
    if h < 24 or w < 24:
        raise UnsupportedImageError(
            f"Image resolution is too small ({w}x{h}). Minimum supported is 24x24."
        )
    return rgb, orig_mode


def to_luminance(rgb: np.ndarray) -> np.ndarray:
    """Compute perceptual Rec.709 luminance in float32 [0.0, 1.0]."""
    arr = rgb.astype(np.float32) / 255.0
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    return np.clip(lum, 0.0, 1.0)


def analyze_image(rgb: np.ndarray, path: str, color_mode: str) -> ImageAnalysis:
    """Analyze resolution, lighting, contrast, sharpness, and balance."""
    h, w = rgb.shape[:2]
    lum = to_luminance(rgb)
    mean_lum = float(np.mean(lum))
    contrast_std = float(np.std(lum))
    p5, p95 = np.percentile(lum, [5, 95])

    gray_u8 = (lum * 255.0).astype(np.uint8)
    lap_var = float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())

    mid = w // 2
    left_mean = float(np.mean(lum[:, :mid])) if mid > 0 else mean_lum
    right_mean = float(np.mean(lum[:, mid:])) if mid < w else mean_lum
    balance = float(np.clip((right_mean - left_mean) / max(mean_lum, 0.08), -1.0, 1.0))

    if mean_lum < 0.30:
        exposure = "underexposed"
    elif mean_lum > 0.78:
        exposure = "overexposed"
    elif contrast_std < 0.13:
        exposure = "low-contrast"
    else:
        exposure = "balanced"

    return ImageAnalysis(
        path=str(path),
        width=w,
        height=h,
        aspect_ratio=float(w) / float(h),
        color_mode=color_mode,
        mean_luminance=mean_lum,
        contrast_std=contrast_std,
        dynamic_range_p5_p95=(float(p5), float(p95)),
        sharpness_laplacian=lap_var,
        lighting_balance=balance,
        exposure_label=exposure,
    )


def maybe_level_roll(
    rgb: np.ndarray,
    face: FaceAnalysis,
    config: RenderConfig,
) -> Tuple[np.ndarray, FaceAnalysis]:
    """Optionally level small head tilt while rotating masks and landmarks cleanly."""
    if not config.level_head_roll or not face.detected:
        return rgb, face
    angle = face.roll_angle_deg
    if abs(angle) < 2.0 or abs(angle) > config.max_auto_roll_deg:
        return rgb, face

    h, w = rgb.shape[:2]
    if face.left_eye_center and face.right_eye_center:
        cx = 0.5 * (face.left_eye_center[0] + face.right_eye_center[0])
        cy = 0.5 * (face.left_eye_center[1] + face.right_eye_center[1])
    else:
        bx, by, bw, bh = face.bbox
        cx, cy = bx + bw * 0.5, by + bh * 0.4

    mat = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rot_rgb = cv2.warpAffine(
        rgb,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    new_masks: Dict[str, np.ndarray] = {}
    for name, mask in face.region_masks.items():
        new_masks[name] = cv2.warpAffine(
            mask,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )

    new_landmarks = None
    if face.landmarks is not None:
        ones = np.ones((face.landmarks.shape[0], 1), dtype=np.float32)
        homog = np.hstack([face.landmarks, ones])
        new_landmarks = (homog @ mat.T).astype(np.float32)

    def _rot_pt(pt: Optional[Tuple[float, float]]) -> Optional[Tuple[float, float]]:
        if pt is None:
            return None
        x = mat[0, 0] * pt[0] + mat[0, 1] * pt[1] + mat[0, 2]
        y = mat[1, 0] * pt[0] + mat[1, 1] * pt[1] + mat[1, 2]
        return (float(x), float(y))

    updated = FaceAnalysis(
        detected=face.detected,
        backend=face.backend,
        face_count=face.face_count,
        bbox=face.bbox,
        roll_angle_deg=0.0,
        landmarks=new_landmarks,
        has_iris_landmarks=face.has_iris_landmarks,
        left_eye_center=_rot_pt(face.left_eye_center),
        right_eye_center=_rot_pt(face.right_eye_center),
        inter_eye_distance=face.inter_eye_distance,
        eye_region_ratio=face.eye_region_ratio,
        face_area_ratio=face.face_area_ratio,
        region_masks=new_masks,
        warnings=list(face.warnings),
    )
    return rot_rgb, updated


def compute_portrait_crop(
    rgb: np.ndarray,
    face: FaceAnalysis,
    config: RenderConfig,
) -> Tuple[int, int, int, int]:
    """Compute an intelligent portrait crop box (x1, y1, x2, y2) without distortion.

    Preserves generous margin for hair, jawline, and neck while ensuring the face
    occupies a flattering, recognizable proportion of the terminal frame.
    """
    h, w = rgb.shape[:2]
    if not config.auto_crop or not face.detected:
        return (0, 0, w, h)

    bx, by, bw, bh = face.bbox
    cx = bx + bw * 0.5

    # Expand generously upward for hair/hairline and gently downward for neck/shoulders.
    y1 = by - bh * config.crop_margin_top
    y2 = by + bh * (1.0 + config.crop_margin_bottom)
    x1 = bx - bw * config.crop_margin_sides
    x2 = bx + bw * (1.0 + config.crop_margin_sides)

    # Keep the crop nicely balanced horizontally around the face center.
    half_w = max(cx - x1, x2 - cx)
    x1 = cx - half_w
    x2 = cx + half_w

    # If target height is explicitly requested, adapt crop aspect ratio cleanly
    # (never stretching the face).
    if config.height is not None and config.height > 0:
        desired_aspect = (config.width * config.char_aspect) / float(config.height)
        crop_w = x2 - x1
        crop_h = y2 - y1
        cur_aspect = crop_w / max(crop_h, 1.0)
        if cur_aspect < desired_aspect:
            new_w = crop_h * desired_aspect
            x1 = cx - new_w * 0.5
            x2 = cx + new_w * 0.5
        elif cur_aspect > desired_aspect:
            new_h = crop_w / desired_aspect
            cy = 0.5 * (y1 + y2)
            y1 = cy - new_h * 0.5
            y2 = cy + new_h * 0.5

    # Clamp inside image bounds while avoiding distortion.
    ix1 = int(np.clip(np.floor(x1), 0, w - 1))
    iy1 = int(np.clip(np.floor(y1), 0, h - 1))
    ix2 = int(np.clip(np.ceil(x2), ix1 + 16, w))
    iy2 = int(np.clip(np.ceil(y2), iy1 + 16, h))

    # Avoid micro-cropping tiny differences when photo is already well framed.
    if (ix2 - ix1) >= 0.94 * w and (iy2 - iy1) >= 0.94 * h:
        return (0, 0, w, h)
    return (ix1, iy1, ix2, iy2)


def compute_grid_size(
    crop_w: int,
    crop_h: int,
    config: RenderConfig,
) -> Tuple[int, int]:
    """Compute (cols, rows) preserving the exact facial aspect ratio in monospace."""
    cols = max(24, int(config.width))
    if config.height is not None and config.height > 0:
        rows = max(12, int(config.height))
    else:
        aspect = float(crop_h) / max(float(crop_w), 1.0)
        rows = max(12, int(round(cols * aspect * config.char_aspect)))
    return cols, rows


def soft_enhance_portrait(
    crop_rgb: np.ndarray,
    crop_masks: Dict[str, np.ndarray],
    analysis: ImageAnalysis,
    config: RenderConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Produce a soft, romantic, high-clarity luminance image at working resolution.

    Balances gentle illumination normalization, noise reduction on skin planes,
    subtle local contrast (CLAHE), highlight protection, and shadow lift so the
    face stays luminous and expressive instead of harsh or hollow.

    Returns:
        Tuple of (enhanced_lum_float32, rgb_uint8_denoised).
    """
    lum = to_luminance(crop_rgb)
    # 1. Gentle exposure compensation derived from image analysis.
    auto_gamma = 1.0
    if analysis.exposure_label == "underexposed":
        auto_gamma = float(np.clip(analysis.mean_luminance / 0.44, 0.68, 0.92))
    elif analysis.exposure_label == "overexposed":
        auto_gamma = float(np.clip(analysis.mean_luminance / 0.60, 1.08, 1.32))

    # Apply combined gamma softly before local enhancement.
    eff_gamma = float(np.clip(config.gamma * auto_gamma, 0.55, 1.75))
    lum = np.power(np.clip(lum, 1e-4, 1.0), eff_gamma)

    # 2. Edge-preserving bilateral filter so cheeks/forehead remain silky-smooth
    #    while eyebrows, eyelids, lips, and nose edges remain crisp.
    lum_u8 = np.clip(lum * 255.0, 0, 255).astype(np.uint8)
    sigma_color = 14.0 + 28.0 * float(np.clip(config.denoise_strength, 0.0, 1.0))
    sigma_space = 5.0 + 8.0 * float(np.clip(config.denoise_strength, 0.0, 1.0))
    smooth_u8 = cv2.bilateralFilter(lum_u8, d=7, sigmaColor=sigma_color, sigmaSpace=sigma_space)

    # Preserve extra crispness inside eye/brow/lip regions.
    feature_mask = np.zeros_like(lum, dtype=np.float32)
    for key in ("left_eye", "right_eye", "left_brow", "right_brow", "lips"):
        if key in crop_masks:
            feature_mask = np.maximum(feature_mask, crop_masks[key])
    smooth_f = smooth_u8.astype(np.float32) / 255.0
    blend_alpha = np.clip(feature_mask * 0.72, 0.0, 0.72)
    lum = smooth_f * (1.0 - blend_alpha) + lum * blend_alpha

    # 3. Gentle CLAHE for subtle sculptural planes (nose bridge, cheekbones, lips).
    if config.clahe_clip > 0.05:
        work_u8 = np.clip(lum * 255.0, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(
            clipLimit=float(np.clip(config.clahe_clip, 0.5, 3.5)),
            tileGridSize=(8, 8),
        )
        clahe_f = clahe.apply(work_u8).astype(np.float32) / 255.0
        # Blend modestly inside face and lightly outside so skin stays soft.
        face_m = crop_masks.get("face_oval", np.full_like(lum, 0.6))
        clahe_w = 0.28 + 0.18 * face_m
        lum = lum * (1.0 - clahe_w) + clahe_f * clahe_w

    # 4. Soft unsharp mask for fine detail preservation.
    if config.sharpness > 0.01:
        blurred = cv2.GaussianBlur(lum, (0, 0), sigmaX=1.4)
        detail = lum - blurred
        lum = np.clip(lum + detail * float(config.sharpness), 0.0, 1.0)

    # 5. Gentle brightness & S-curve contrast centered on skin midtones.
    #    Uses a smooth Hermite/tanh-style roll-off so highlights glow and shadows stay velvety.
    mid = float(np.median(lum[crop_masks["face_oval"] > 0.3])) if (
        "face_oval" in crop_masks and np.any(crop_masks["face_oval"] > 0.3)
    ) else 0.52
    centered = (lum - mid) * float(config.contrast) + mid + float(config.brightness)
    lum = np.clip(centered, 0.0, 1.0)

    # Soft shadow lift + highlight roll-off (no harsh black sockets, no blown skin).
    # Keep studio background fading strictly applied AFTER floor lift so quiet
    # backgrounds can dissolve cleanly into silent space.
    floor_v = float(np.clip(config.soft_shadow_floor, 0.0, 0.25))
    ceil_v = float(np.clip(config.highlight_rolloff, 0.78, 1.0))
    lum = floor_v + (ceil_v - floor_v) * lum

    # 6. Romantic soft studio backdrop fade + vignette strictly outside subject!
    #    On dark terminals, dissolving a flat bright wall toward soft twilight darkness
    #    (while keeping face, hair, neck, and shoulders untouched) makes the portrait
    #    glow naturally instead of looking like a cutout inside a bright wall rectangle.
    #    On light paper, softening the backdrop toward airy cream keeps the face luminous.
    h, w = lum.shape
    subject_guard = np.maximum(
        crop_masks.get("face_oval", np.zeros_like(lum)),
        crop_masks.get("hair", np.zeros_like(lum)),
    )
    if config.background_fade > 0.01 and np.any(subject_guard > 0.2):
        # Estimate backdrop color from top corners.
        tw = max(8, w // 12)
        th = max(8, h // 14)
        corners = np.concatenate(
            [crop_rgb[:th, :tw].reshape(-1, 3), crop_rgb[:th, -tw:].reshape(-1, 3)],
            axis=0,
        ).astype(np.float32)
        bg_med = np.median(corners, axis=0)
        bg_dist = np.linalg.norm(crop_rgb.astype(np.float32) - bg_med, axis=2) / 255.0
        # Soft background probability where color matches corners AND outside face/hair.
        bg_prob = np.clip((0.18 - bg_dist) / 0.14, 0.0, 1.0)
        bg_prob = bg_prob * (1.0 - np.clip(subject_guard * 1.15, 0.0, 1.0))
        # Feather smoothly so hair wisps blend organically with zero halo edges!
        bg_prob = cv2.GaussianBlur(bg_prob, (0, 0), sigmaX=max(4.0, w * 0.014))
        target_studio = 0.00 if config.background == BackgroundPolarity.DARK else 0.99
        fade_w = np.clip(bg_prob * float(np.clip(config.background_fade, 0.0, 1.0)), 0.0, 0.96)
        lum = lum * (1.0 - fade_w) + target_studio * fade_w

    if config.vignette_strength > 0.01:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        ny = (yy - h * 0.44) / (h * 0.62)
        nx = (xx - w * 0.50) / (w * 0.56)
        radial = np.clip((nx * nx + ny * ny - 0.46) / 1.05, 0.0, 1.0)
        vig = radial * radial * (1.0 - np.clip(subject_guard * 0.95, 0.0, 1.0))
        target_bg = 0.00 if config.background == BackgroundPolarity.DARK else 0.99
        vig_w = vig * float(np.clip(config.vignette_strength, 0.0, 0.92))
        lum = lum * (1.0 - vig_w) + target_bg * vig_w

    # Lightly denoised RGB for natural true-color terminal rendering.
    rgb_soft = cv2.bilateralFilter(crop_rgb, d=5, sigmaColor=18, sigmaSpace=5)
    return np.clip(lum, 0.0, 1.0).astype(np.float32), rgb_soft


def resample_to_grid(
    image: np.ndarray,
    cols: int,
    rows: int,
    is_mask: bool = False,
) -> np.ndarray:
    """High-quality area-downsampling (or cubic upsampling) to exact terminal grid."""
    h, w = image.shape[:2]
    if is_mask:
        interp = cv2.INTER_AREA if (w > cols or h > rows) else cv2.INTER_LINEAR
        out = cv2.resize(image.astype(np.float32), (cols, rows), interpolation=interp)
        return np.clip(out, 0.0, 1.0)
    interp = cv2.INTER_AREA if (w > cols or h > rows) else cv2.INTER_CUBIC
    return cv2.resize(image, (cols, rows), interpolation=interp)
