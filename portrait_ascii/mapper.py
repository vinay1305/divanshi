"""Advanced ASCII character mapping with font-calibrated ramps, regional density,
and landmark-guided directional edge rendering.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import BackgroundPolarity, RenderConfig

# Carefully curated character sets (empirically calibrated inside exact cell box).
RAW_RAMPS: Dict[str, str] = {
    # Soft, expressive graphite-like palette avoiding harsh spiky glyphs near skin/eyes.
    "romantic_soft": " .',:;irsxnoaehdbkqpmw0OGQ8MWB",
    # Fine smooth portrait ramp with many subtle midtones (all standard printable ASCII).
    "romantic_fine": " .'`^,:;Il!i~+_-<>?][}{)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*MW&8B",
    # Classic ASCII ramp requested for traditional terminal compatibility.
    "classic": " .,:;-=+*#%&8WM@",
    # Extended ramp with smooth monospace punctuation + rich ASCII detail
    # (avoids distracting floating diacritics and blocky stippled box chars).
    "extended": " ·.'`^,:;~-_=+*!iIl|/\\()rcvznuosae0OQCJXYmwqpdbkh8#MW&%B@",
}

# Characters considered visually harsh/heavy around delicate eye sockets on light bg
# (or overly glaring around eye highlights on dark bg).
HARSH_DENSE_CHARS = set("@%#▓█&")
SOFT_REPLACEMENT_MAP = {
    "@": "M",
    "%": "8",
    "#": "H",
    "▓": "▒",
    "█": "▓",
    "&": "W",
}

# Monospace font candidates for accurate empirical ink-coverage measurement.
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\cour.ttf",
    r"C:\Windows\Fonts\lucon.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.ttf",
]


def find_monospace_font(size: int = 24) -> Optional[ImageFont.FreeTypeFont]:
    """Find a crisp system monospace TrueType font for calibration and PNG export."""
    for candidate in FONT_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size=size)
            except OSError:
                continue
    return None


@lru_cache(maxsize=8)
def calibrate_ramp(ramp: str, remove_duplicates: bool = True) -> Tuple[str, np.ndarray]:
    """Sort characters by ACTUAL mean ink coverage over the monospace cell box.

    Returns:
        (sorted_ramp_string, normalized_densities_0_to_1)
        where 0.0 = space (no ink) and 1.0 = densest glyph.
    """
    unique_chars: List[str] = []
    seen = set()
    for ch in ramp:
        if remove_duplicates and ch in seen:
            continue
        seen.add(ch)
        unique_chars.append(ch)
    if " " not in unique_chars:
        unique_chars.insert(0, " ")

    font_size = 32
    font = find_monospace_font(size=font_size)
    if font is None:
        densities = np.linspace(0.0, 1.0, len(unique_chars), dtype=np.float32)
        return "".join(unique_chars), densities

    # Measure the exact rendered monospace cell box (advance_width x line_height)
    # so glyph density exactly matches how the terminal displays it!
    probe = Image.new("L", (80, 80), 0)
    probe_draw = ImageDraw.Draw(probe)
    cell_w = max(12, int(round(probe_draw.textlength("M", font=font))))
    cell_h = max(20, int(round(font_size * 1.15)))

    scores: List[Tuple[float, str]] = []
    for ch in unique_chars:
        if ch == " ":
            scores.append((0.0, ch))
            continue
        # Tile a 3x3 block and measure the center cell to accurately capture
        # true visual coverage without cropping descenders/ascenders.
        img = Image.new("L", (cell_w * 3, cell_h * 3), 0)
        draw = ImageDraw.Draw(img)
        draw.text((cell_w, cell_h), ch, fill=255, font=font)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        cov = float(np.sum(arr) / (cell_w * cell_h))
        scores.append((cov, ch))

    scores.sort(key=lambda item: item[0])
    chars = [c for _, c in scores]
    raw_d = np.array([d for d, _ in scores], dtype=np.float32)
    d_max = float(np.max(raw_d)) if np.max(raw_d) > 1e-6 else 1.0
    # Apply gentle perceptual gamma so spacing matches human perceived brightness.
    norm_d = np.power(np.clip(raw_d / d_max, 0.0, 1.0), 0.90).astype(np.float32)
    norm_d[0] = 0.0
    return "".join(chars), norm_d


def get_ramp(config: RenderConfig) -> Tuple[str, np.ndarray]:
    """Return calibrated (ramp_chars, ink_densities_0_to_1) for the config."""
    if config.custom_ramp and len(config.custom_ramp) >= 4:
        return calibrate_ramp(config.custom_ramp)
    raw = RAW_RAMPS.get(config.ramp_name, RAW_RAMPS["romantic_soft"])
    return calibrate_ramp(raw)


def _direction_to_char(angle_deg: float, is_upper_lid: bool = False) -> str:
    """Map an edge tangent angle in [0, 180) to a delicate ASCII contour glyph.

    Note: input `angle_deg` is the edge TANGENT orientation (perpendicular to gradient).
    """
    a = angle_deg % 180.0
    if a < 22.5 or a >= 157.5:
        return "'" if is_upper_lid else "-"
    if 22.5 <= a < 67.5:
        return "\\"
    if 67.5 <= a < 112.5:
        return "|"
    return "/"


def _build_region_maps(
    rows: int,
    cols: int,
    grid_masks: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    zeros = np.zeros((rows, cols), dtype=np.float32)
    eyes = np.maximum(
        grid_masks.get("left_eye", zeros),
        grid_masks.get("right_eye", zeros),
    )
    upper_lids = np.maximum(
        grid_masks.get("left_upper_lid", zeros),
        grid_masks.get("right_upper_lid", zeros),
    )
    lower_lids = np.maximum(
        grid_masks.get("left_lower_lid", zeros),
        grid_masks.get("right_lower_lid", zeros),
    )
    brows = np.maximum(
        grid_masks.get("left_brow", zeros),
        grid_masks.get("right_brow", zeros),
    )
    iris = np.maximum(
        grid_masks.get("left_iris", zeros),
        grid_masks.get("right_iris", zeros),
    )
    sockets = grid_masks.get("eye_sockets", zeros)
    nose_c = grid_masks.get("nose_contour", zeros)
    lips = grid_masks.get("lips", zeros)
    lip_line = grid_masks.get("lip_line", zeros)
    jaw = grid_masks.get("jawline", zeros)
    skin = grid_masks.get("skin_smooth", zeros)
    hair = grid_masks.get("hair", zeros)
    return {
        "eyes": eyes,
        "upper_lids": upper_lids,
        "lower_lids": lower_lids,
        "brows": brows,
        "iris": iris,
        "sockets": sockets,
        "nose_c": nose_c,
        "lips": lips,
        "lip_line": lip_line,
        "jaw": jaw,
        "skin": skin,
        "hair": hair,
    }


def _ordered_lookup_index(target_ink: np.ndarray, ramp_densities: np.ndarray) -> np.ndarray:
    """Find nearest index in monotonically sorted ramp_densities using binary search."""
    flat = np.clip(target_ink.ravel(), 0.0, 1.0)
    idx = np.searchsorted(ramp_densities, flat, side="left")
    idx = np.clip(idx, 0, len(ramp_densities) - 1)
    prev_idx = np.clip(idx - 1, 0, len(ramp_densities) - 1)
    use_prev = np.abs(flat - ramp_densities[prev_idx]) < np.abs(flat - ramp_densities[idx])
    best = np.where(use_prev, prev_idx, idx)
    return best.reshape(target_ink.shape)


def map_portrait_to_chars(
    lum_grid: np.ndarray,
    grid_masks: Dict[str, np.ndarray],
    config: RenderConfig,
    hi_res_lum: Optional[np.ndarray] = None,
) -> Tuple[List[str], np.ndarray]:
    """Convert a processed luminance grid into aligned ASCII lines.

    Args:
        lum_grid: float32 [0, 1] array of shape (rows, cols) where 0=dark, 1=bright.
        grid_masks: landmark region masks resampled to (rows, cols).
        config: active RenderConfig.
        hi_res_lum: optional higher-resolution luminance for cleaner edge orientation.

    Returns:
        Tuple of:
          - list of fixed-width character strings (length == rows)
          - perceived visual luminance float32 array (rows, cols) matching the
            chosen background polarity (0=dark, 1=bright) for objective evaluation.
    """
    rows, cols = lum_grid.shape
    ramp, ramp_d = get_ramp(config)
    regions = _build_region_maps(rows, cols, grid_masks)
    density_map = {ch: float(d) for ch, d in zip(ramp, ramp_d)}

    # Convert perceived luminance into desired glyph ink coverage [0, 1].
    # - Light background (dark ink on white): dark pixel -> HIGH ink density.
    # - Dark background (bright glyphs on dark terminal): bright pixel -> HIGH ink density
    #   so highlights glow warmly and shadows stay dark (never a creepy photo-negative!).
    if config.background == BackgroundPolarity.LIGHT:
        ink = 1.0 - lum_grid
    else:
        ink = lum_grid.copy()

    # Apply subtle global density control centered cleanly so tones stay balanced.
    dens = float(np.clip(config.density, 0.55, 1.55))
    ink = np.clip(np.power(np.clip(ink, 1e-4, 1.0), 1.0 / dens), 0.0, 1.0)

    # Gently soften peak ink on light bg (around eyes/sockets) and keep dark bg
    # skin glowing smoothly without flat glare.
    if config.background == BackgroundPolarity.LIGHT:
        eye_guard = np.maximum(regions["sockets"] * 0.65, regions["skin"] * 0.25)
        ink = np.minimum(ink, 0.94 - 0.16 * eye_guard)
    else:
        # On dark background, gently protect soft mid-range so skin doesn't clip solid.
        ink = ink * 0.96

    # Build a mild perceptual dither inside smooth skin/background ONLY (tiny amplitude)
    # to eliminate contour banding while keeping zero salt-and-pepper noise!
    bayer_4x4 = (
        np.array(
            [
                [0, 8, 2, 10],
                [12, 4, 14, 6],
                [3, 11, 1, 9],
                [15, 7, 13, 5],
            ],
            dtype=np.float32,
        )
        / 16.0
        - 0.5
    )
    dither_tile = np.tile(bayer_4x4, ((rows + 3) // 4, (cols + 3) // 4))[:rows, :cols]
    step = 1.0 / max(len(ramp) - 1, 1)
    # Suppress dithering inside eyes/brows/lips so features stay razor clean.
    no_dither = np.clip(
        np.maximum.reduce([regions["eyes"], regions["brows"], regions["lips"]]),
        0.0,
        1.0,
    )
    dither_amp = step * 0.42 * (1.0 - 0.85 * no_dither)
    ink_dithered = np.clip(ink + dither_tile * dither_amp, 0.0, 1.0)

    idx_grid = _ordered_lookup_index(ink_dithered, ramp_d)
    char_grid = np.array([[ramp[idx_grid[r, c]] for c in range(cols)] for r in range(rows)], dtype="<U1")

    # Replace harsh spiky chars (`@`, `%`, `#`, `▓`) inside delicate eye/socket zones.
    delicate_zone = np.maximum(regions["eyes"], regions["sockets"] * 0.8)
    for r in range(rows):
        for c in range(cols):
            if delicate_zone[r, c] > 0.35:
                ch = char_grid[r, c]
                if ch in HARSH_DENSE_CHARS:
                    repl = SOFT_REPLACEMENT_MAP.get(ch, ch)
                    if repl in ramp:
                        char_grid[r, c] = repl

    # Compute gradient magnitude & tangent orientation (preferring hi-res luminance!).
    # CRITICAL: Directional edge strokes are ONLY applied delicately along true
    # structural contours (jawline, outer hair curve, nose wings, upper eyelid edge)
    # AND only when the glyph doesn't clash harshly with the cell's tonal density.
    if config.use_directional_edges and config.edge_enhance > 0.02:
        if hi_res_lum is not None:
            grad_src = cv2.resize(
                hi_res_lum.astype(np.float32),
                (cols * 2, rows * 2),
                interpolation=cv2.INTER_AREA,
            )
            gx_hi = cv2.Sobel(grad_src, cv2.CV_32F, 1, 0, ksize=3)
            gy_hi = cv2.Sobel(grad_src, cv2.CV_32F, 0, 1, ksize=3)
            gx = cv2.resize(gx_hi, (cols, rows), interpolation=cv2.INTER_AREA)
            gy = cv2.resize(gy_hi, (cols, rows), interpolation=cv2.INTER_AREA)
        else:
            gx = cv2.Sobel(lum_grid.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(lum_grid.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)

        gy_corr = gy / max(float(config.char_aspect), 0.35)
        mag = np.hypot(gx, gy_corr)
        mag_norm = mag / (float(np.percentile(mag, 97)) + 1e-5)
        tangent_deg = (np.degrees(np.arctan2(gy_corr, gx)) + 90.0) % 180.0

        edge_s = float(np.clip(config.edge_enhance, 0.0, 1.5))
        base_thr = 0.85 / max(edge_s, 0.25)

        for r in range(rows):
            for c in range(cols):
                m = float(mag_norm[r, c])
                if m < base_thr * 0.55:
                    continue
                # Never overwrite smooth skin, hair interiors, or iris/pupil interiors
                # with wireframe dashes! Let smooth tonal shading carry likeness.
                if regions["skin"][r, c] > 0.35:
                    continue
                if regions["iris"][r, c] > 0.20:
                    continue

                is_upper_lid = regions["upper_lids"][r, c] > 0.50
                is_lower_lid = regions["lower_lids"][r, c] > 0.50
                is_lip_line = regions["lip_line"][r, c] > 0.50
                is_nose = regions["nose_c"][r, c] > 0.45
                is_jaw = regions["jaw"][r, c] > 0.55

                if not (is_upper_lid or is_lower_lid or is_lip_line or is_nose or is_jaw):
                    continue

                local_thr = base_thr
                if is_jaw:
                    local_thr *= 0.82
                elif is_nose or is_lip_line:
                    local_thr *= 0.88
                elif is_upper_lid or is_lower_lid:
                    local_thr *= 0.96

                if m < local_thr:
                    continue

                ang = float(tangent_deg[r, c])
                edge_ch = _direction_to_char(ang, is_upper_lid=is_upper_lid)
                if is_lower_lid and edge_ch in ("-", "'"):
                    edge_ch = "."
                elif is_lip_line and edge_ch in ("-", "'"):
                    edge_ch = "-" if config.background == BackgroundPolarity.DARK else "_"
                elif is_upper_lid and edge_ch in ("'", "-"):
                    edge_ch = "-" if config.background == BackgroundPolarity.DARK else "_"

                # Only substitute when the edge glyph visually harmonizes with the cell's ink!
                cur_ink = float(ink[r, c])
                if edge_ch in ("'", ".", ","):
                    est_ink = 0.14
                elif edge_ch in ("-", "_", "~"):
                    est_ink = 0.22
                else:
                    est_ink = 0.28
                if abs(est_ink - cur_ink) > 0.30:
                    continue
                char_grid[r, c] = edge_ch

    # Convert character grid back into perceived visual luminance map [0, 1].
    default_d = 0.25
    ink_out = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            ch = char_grid[r, c]
            d = density_map.get(ch)
            if d is None:
                # Approximate visual coverage for directional edge glyphs.
                if ch in ("'", "`", "."):
                    d = 0.10
                elif ch in (",", "-", "_"):
                    d = 0.18
                elif ch in ("~", "/", "\\"):
                    d = 0.24
                elif ch == "|":
                    d = 0.26
                else:
                    d = default_d
            ink_out[r, c] = d

    perceived_lum = (1.0 - ink_out) if config.background == BackgroundPolarity.LIGHT else ink_out
    lines = ["".join(char_grid[r]) for r in range(rows)]
    return lines, np.clip(perceived_lum, 0.0, 1.0)
