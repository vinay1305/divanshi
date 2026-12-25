"""Configuration, presets, and data structures for ASCII portrait rendering."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np


class RenderMode(str, Enum):
    """Supported portrait rendering modes."""

    PORTRAIT = "portrait"
    EYE_DETAIL = "eye_detail"
    HIGH_RES = "high_res"
    CLASSIC = "classic"
    EXTENDED = "extended"


class ColorMode(str, Enum):
    """Terminal color rendering modes."""

    NONE = "none"
    ANSI_GRAY = "ansi_gray"
    TRUE_COLOR = "true_color"
    WARM_SEPIA = "warm_sepia"


class BackgroundPolarity(str, Enum):
    """Whether the output will be viewed on a dark or light background."""

    DARK = "dark"
    LIGHT = "light"


@dataclass
class RenderConfig:
    """All tunable parameters controlling portrait preprocessing and rendering."""

    mode: RenderMode = RenderMode.PORTRAIT
    width: int = 100
    height: Optional[int] = None
    char_aspect: float = 0.50  # width / height ratio of a typical monospace cell

    # Tone and preprocessing parameters
    contrast: float = 1.05
    brightness: float = 0.0  # [-0.5, 0.5] additive normalized shift
    gamma: float = 1.0  # < 1 brightens midtones softly, > 1 deepens midtones
    sharpness: float = 0.45  # unsharp mask weight
    clahe_clip: float = 1.35  # gentle local contrast (keeps skin soft & romantic)
    denoise_strength: float = 0.55  # edge-preserving bilateral smoothing weight

    # Feature & artistic controls
    density: float = 1.0  # tonal density multiplier (>1 fuller ink, <1 airier)
    eye_enhance: float = 1.15  # dedicated eye/iris/eyelid/brow enhancement strength
    edge_enhance: float = 0.28  # delicate directional contour stroke strength
    soft_shadow_floor: float = 0.03  # gentle velvety floor (keeps hair/eyes defined)
    highlight_rolloff: float = 0.98  # protects delicate luminous highlights
    vignette_strength: float = 0.52  # gentle romantic background softening
    background_fade: float = 0.85  # softly quiets flat studio backdrop around subject

    # Cropping & alignment
    auto_crop: bool = True
    crop_margin_top: float = 0.58  # preserves full hair/hairline
    crop_margin_bottom: float = 0.38  # includes gentle neck/collar contour
    crop_margin_sides: float = 0.52  # graceful portrait framing
    level_head_roll: bool = False  # preserve natural head tilt by default
    max_auto_roll_deg: float = 14.0
    allow_no_face_fallback: bool = False

    # Character selection & terminal output
    ramp_name: str = "romantic_soft"
    custom_ramp: Optional[str] = None
    use_directional_edges: bool = True
    color_mode: ColorMode = ColorMode.NONE
    background: BackgroundPolarity = BackgroundPolarity.DARK
    clamp_to_terminal: bool = True
    eye_band_detail_boost: bool = False  # extra tonal/edge resolution in eye band

    # Optimization
    optimize: bool = True
    max_iterations: int = 6

    def clone(self, **overrides) -> "RenderConfig":
        """Return a shallow copy with selected fields replaced."""
        return replace(self, **overrides)


# Preset definitions tuned for soft, romantic, high-resemblance results.
MODE_PRESETS: Dict[RenderMode, Dict] = {
    RenderMode.PORTRAIT: {
        "width": 100,
        "contrast": 1.12,
        "brightness": 0.01,
        "gamma": 0.96,
        "sharpness": 0.50,
        "clahe_clip": 1.45,
        "denoise_strength": 0.56,
        "density": 1.00,
        "eye_enhance": 1.25,
        "edge_enhance": 0.22,
        "soft_shadow_floor": 0.03,
        "highlight_rolloff": 0.98,
        "vignette_strength": 0.52,
        "background_fade": 0.85,
        "ramp_name": "romantic_soft",
        "use_directional_edges": True,
        "eye_band_detail_boost": False,
    },
    RenderMode.EYE_DETAIL: {
        "width": 128,
        "contrast": 1.15,
        "brightness": 0.01,
        "gamma": 0.95,
        "sharpness": 0.64,
        "clahe_clip": 1.60,
        "denoise_strength": 0.46,
        "density": 1.02,
        "eye_enhance": 1.60,
        "edge_enhance": 0.26,
        "soft_shadow_floor": 0.03,
        "highlight_rolloff": 0.99,
        "vignette_strength": 0.50,
        "background_fade": 0.85,
        "ramp_name": "romantic_fine",
        "use_directional_edges": True,
        "eye_band_detail_boost": True,
    },
    RenderMode.HIGH_RES: {
        "width": 160,
        "contrast": 1.12,
        "brightness": 0.01,
        "gamma": 0.96,
        "sharpness": 0.55,
        "clahe_clip": 1.45,
        "denoise_strength": 0.48,
        "density": 1.02,
        "eye_enhance": 1.35,
        "edge_enhance": 0.20,
        "soft_shadow_floor": 0.03,
        "highlight_rolloff": 0.98,
        "vignette_strength": 0.50,
        "background_fade": 0.84,
        "ramp_name": "romantic_fine",
        "use_directional_edges": True,
        "eye_band_detail_boost": False,
    },
    RenderMode.CLASSIC: {
        "width": 100,
        "contrast": 1.14,
        "brightness": 0.01,
        "gamma": 0.96,
        "sharpness": 0.50,
        "clahe_clip": 1.45,
        "denoise_strength": 0.52,
        "density": 1.00,
        "eye_enhance": 1.25,
        "edge_enhance": 0.18,
        "soft_shadow_floor": 0.03,
        "highlight_rolloff": 0.98,
        "vignette_strength": 0.50,
        "background_fade": 0.84,
        "ramp_name": "classic",
        "use_directional_edges": True,
        "eye_band_detail_boost": False,
    },
    RenderMode.EXTENDED: {
        "width": 124,
        "contrast": 1.12,
        "brightness": 0.01,
        "gamma": 0.96,
        "sharpness": 0.52,
        "clahe_clip": 1.45,
        "denoise_strength": 0.50,
        "density": 1.02,
        "eye_enhance": 1.35,
        "edge_enhance": 0.20,
        "soft_shadow_floor": 0.03,
        "highlight_rolloff": 0.98,
        "vignette_strength": 0.50,
        "background_fade": 0.84,
        "ramp_name": "extended",
        "use_directional_edges": True,
        "eye_band_detail_boost": False,
    },
}


def create_config_for_mode(mode: RenderMode | str, **overrides) -> RenderConfig:
    """Create a RenderConfig initialized from a preset mode plus user overrides."""
    if isinstance(mode, str):
        mode = RenderMode(mode.lower())
    preset = dict(MODE_PRESETS[mode])
    preset["mode"] = mode
    for key, value in overrides.items():
        if value is not None:
            preset[key] = value
    return RenderConfig(**preset)


@dataclass
class ImageAnalysis:
    """Diagnostic statistics computed from the input photograph."""

    path: str
    width: int
    height: int
    aspect_ratio: float
    color_mode: str
    mean_luminance: float
    contrast_std: float
    dynamic_range_p5_p95: Tuple[float, float]
    sharpness_laplacian: float
    lighting_balance: float  # -1 left bright, 0 balanced, +1 right bright
    exposure_label: str  # "balanced", "underexposed", "overexposed", "low-contrast"


@dataclass
class FaceAnalysis:
    """Detected facial geometry, landmarks, and semantic soft masks."""

    detected: bool
    backend: str  # "mediapipe_tasks", "mediapipe_mesh", "opencv_haar", "none"
    face_count: int
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) in source image pixels
    roll_angle_deg: float
    landmarks: Optional[np.ndarray] = None  # shape (N, 2) float32 in image coords
    has_iris_landmarks: bool = False
    left_eye_center: Optional[Tuple[float, float]] = None
    right_eye_center: Optional[Tuple[float, float]] = None
    inter_eye_distance: float = 0.0
    eye_region_ratio: float = 0.0  # inter_eye_distance / bbox_width
    face_area_ratio: float = 0.0
    region_masks: Dict[str, np.ndarray] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)


@dataclass
class QualityMetrics:
    """Objective resemblance and aesthetic metrics for one rendered portrait."""

    overall_score: float
    resemblance_corr: float
    eye_resemblance: float
    eye_separation_score: float
    eye_softness_score: float
    brow_clarity: float
    contour_clarity: float
    skin_smoothness: float
    dynamic_range_util: float
    harsh_eye_char_ratio: float
    notes: List[str] = field(default_factory=list)


@dataclass
class IterationRecord:
    """Tracks one candidate run inside the iterative optimizer."""

    iteration: int
    label: str
    score: float
    contrast: float
    gamma: float
    eye_enhance: float
    edge_enhance: float
    density: float
    metrics: QualityMetrics


@dataclass
class WindConfig:
    """Parameters controlling the smooth, romantic continuous wind animation."""

    enabled: bool = False
    fps: int = 24
    loop_seconds: float = 8.0  # seamless periodic loop duration
    strength: float = 1.0  # overall breeze intensity [0.0..2.0]
    speed: float = 1.0  # animation speed multiplier
    direction: str = "right"  # "right" or "left"
    breeze_particles: bool = True  # delicate drifting background motes
    breathing_shimmer: bool = True  # subtle tonal breeze wave across hair/bg/cheeks
    use_alt_screen: bool = True  # cleaner flicker-free terminal playback
    duration: Optional[float] = None  # optional auto-stop seconds (useful for demos/tests)


@dataclass
class RenderResult:
    """Complete output of the portrait generation pipeline."""

    lines: List[str]
    plain_text: str
    ansi_text: str
    width_chars: int
    height_chars: int
    config: RenderConfig
    image_analysis: ImageAnalysis
    face_analysis: FaceAnalysis
    metrics: QualityMetrics
    optimization_history: List[IterationRecord]
    target_gray: np.ndarray  # cropped/processed float32 [0, 1] grid
    target_rgb: np.ndarray  # cropped/aligned uint8 RGB grid
    rendered_density: np.ndarray  # perceived visual luminance map [0, 1]
    grid_masks: Dict[str, np.ndarray] = field(default_factory=dict)
    eye_detail_preview: Optional[List[str]] = None
