"""End-to-end orchestration pipeline combining preprocessing, landmarks,
eye-detail enhancement, mapping, iterative optimization, and terminal rendering.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import (
    IterationRecord,
    RenderConfig,
    RenderResult,
)
from .eye_enhancement import enhance_eye_and_facial_details
from .landmarks import crop_masks, detect_face
from .mapper import map_portrait_to_chars
from .optimizer import (
    build_candidate_configs,
    evaluate_portrait,
    make_iteration_record,
)
from .preprocessing import (
    analyze_image,
    compute_grid_size,
    compute_portrait_crop,
    load_image_readonly,
    maybe_level_roll,
    resample_to_grid,
    soft_enhance_portrait,
)
from .renderer import clamp_width_to_terminal, format_ansi_lines


def _render_eye_closeup(
    enhanced_lum: np.ndarray,
    cropped_masks: Dict[str, np.ndarray],
    config: RenderConfig,
    target_width: int = 86,
) -> Optional[List[str]]:
    """Render a dedicated zoomed-in ASCII view of the eyes & eyebrows region."""
    eye_m = np.maximum(
        cropped_masks.get("left_eye", np.zeros_like(enhanced_lum)),
        cropped_masks.get("right_eye", np.zeros_like(enhanced_lum)),
    )
    brow_m = np.maximum(
        cropped_masks.get("left_brow", np.zeros_like(enhanced_lum)),
        cropped_masks.get("right_brow", np.zeros_like(enhanced_lum)),
    )
    combined = np.maximum(eye_m, brow_m)
    ys, xs = np.where(combined > 0.25)
    if ys.size < 20:
        return None

    h, w = enhanced_lum.shape
    y_min, y_max = int(np.min(ys)), int(np.max(ys))
    x_min, x_max = int(np.min(xs)), int(np.max(xs))
    pad_x = max(8, int((x_max - x_min) * 0.16))
    pad_y = max(6, int((y_max - y_min) * 0.35))
    x1, x2 = max(0, x_min - pad_x), min(w, x_max + pad_x)
    y1, y2 = max(0, y_min - pad_y), min(h, y_max + pad_y)
    if (x2 - x1) < 20 or (y2 - y1) < 10:
        return None

    roi_lum = enhanced_lum[y1:y2, x1:x2]
    roi_masks = {k: v[y1:y2, x1:x2] for k, v in cropped_masks.items()}
    cols = max(44, min(target_width, config.width))
    rows = max(10, int(round(cols * (roi_lum.shape[0] / roi_lum.shape[1]) * config.char_aspect)))

    lum_grid = resample_to_grid(roi_lum, cols, rows, is_mask=False)
    grid_masks = {k: resample_to_grid(v, cols, rows, is_mask=True) for k, v in roi_masks.items()}
    close_cfg = config.clone(
        width=cols,
        height=rows,
        edge_enhance=min(1.15, config.edge_enhance * 1.15),
        optimize=False,
    )
    lines, _ = map_portrait_to_chars(lum_grid, grid_masks, close_cfg, hi_res_lum=roi_lum)
    return lines


def _run_single_pass(
    crop_rgb: np.ndarray,
    cropped_masks: Dict[str, np.ndarray],
    img_analysis,
    cfg: RenderConfig,
    cols: int,
    rows: int,
    precomputed_grid_masks: Dict[str, np.ndarray],
    precomputed_rgb_grid: np.ndarray,
):
    enhanced_lum, _ = soft_enhance_portrait(crop_rgb, cropped_masks, img_analysis, cfg)
    enhanced_lum = enhance_eye_and_facial_details(enhanced_lum, cropped_masks, cfg)

    # Resample softly to exact monospace cell dimensions.
    lum_grid = resample_to_grid(enhanced_lum, cols, rows, is_mask=False)

    # Guarantee exact eye/lid/bridge micro-detail survives downsampling.
    if cfg.eye_band_detail_boost and precomputed_grid_masks:
        eye_focus = np.maximum(
            precomputed_grid_masks.get("left_eye", np.zeros((rows, cols), dtype=np.float32)),
            precomputed_grid_masks.get("right_eye", np.zeros((rows, cols), dtype=np.float32)),
        )
        # Keep true local extremes around iris/catchlights gently sharper.
        import cv2

        blur_g = cv2.GaussianBlur(lum_grid, (0, 0), sigmaX=0.85)
        lum_grid = np.clip(lum_grid + (lum_grid - blur_g) * eye_focus * 0.48, 0.0, 1.0)

    lines, perceived_lum = map_portrait_to_chars(
        lum_grid,
        precomputed_grid_masks,
        cfg,
        hi_res_lum=enhanced_lum,
    )
    metrics = evaluate_portrait(lines, lum_grid, perceived_lum, precomputed_grid_masks, cfg)
    return lines, lum_grid, perceived_lum, enhanced_lum, metrics


def generate_portrait(
    image_path: str | Path,
    config: Optional[RenderConfig] = None,
) -> RenderResult:
    """Load, analyze, enhance, optimize, and render an ASCII terminal portrait.

    Never modifies or overwrites the original input image file.
    """
    cfg = config.clone() if config is not None else RenderConfig()
    # Clamp width nicely to interactive terminal width to prevent broken wrapping.
    cfg.width = clamp_width_to_terminal(cfg.width, cfg.clamp_to_terminal)

    rgb, orig_mode = load_image_readonly(image_path)
    img_analysis = analyze_image(rgb, str(image_path), orig_mode)

    face = detect_face(rgb, allow_no_face_fallback=cfg.allow_no_face_fallback)
    rgb, face = maybe_level_roll(rgb, face, cfg)

    crop_box = compute_portrait_crop(rgb, face, cfg)
    x1, y1, x2, y2 = crop_box
    crop_rgb = rgb[y1:y2, x1:x2]
    cropped_masks = crop_masks(face.region_masks, crop_box) if face.region_masks else {}

    cols, rows = compute_grid_size(crop_rgb.shape[1], crop_rgb.shape[0], cfg)
    grid_masks = {k: resample_to_grid(v, cols, rows, is_mask=True) for k, v in cropped_masks.items()}
    rgb_grid = resample_to_grid(crop_rgb, cols, rows, is_mask=False).astype(np.uint8)

    if cfg.optimize and cfg.max_iterations > 1:
        candidates = build_candidate_configs(cfg, cfg.max_iterations)
    else:
        candidates = [("single-pass", cfg.clone())]

    history: List[IterationRecord] = []
    best_bundle: Optional[Tuple] = None
    best_score = -1.0

    for idx, (label, cand_cfg) in enumerate(candidates, start=1):
        lines, lum_grid, perceived_lum, enhanced_lum, metrics = _run_single_pass(
            crop_rgb,
            cropped_masks,
            img_analysis,
            cand_cfg,
            cols,
            rows,
            grid_masks,
            rgb_grid,
        )
        history.append(make_iteration_record(idx, label, cand_cfg, metrics))
        if metrics.overall_score > best_score:
            best_score = metrics.overall_score
            best_bundle = (cand_cfg, lines, lum_grid, perceived_lum, enhanced_lum, metrics)

    assert best_bundle is not None
    best_cfg, best_lines, best_lum_grid, best_perceived, best_enhanced, best_metrics = best_bundle

    plain_text = "\n".join(best_lines)
    ansi_text = format_ansi_lines(best_lines, best_lum_grid, rgb_grid, best_cfg)

    eye_preview = None
    if best_cfg.eye_band_detail_boost and face.detected:
        eye_preview = _render_eye_closeup(best_enhanced, cropped_masks, best_cfg)

    return RenderResult(
        lines=best_lines,
        plain_text=plain_text,
        ansi_text=ansi_text,
        width_chars=cols,
        height_chars=rows,
        config=best_cfg,
        image_analysis=img_analysis,
        face_analysis=face,
        metrics=best_metrics,
        optimization_history=history,
        target_gray=best_lum_grid,
        target_rgb=rgb_grid,
        rendered_density=best_perceived,
        grid_masks=grid_masks,
        eye_detail_preview=eye_preview,
    )
