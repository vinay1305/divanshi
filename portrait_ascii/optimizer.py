"""Objective facial resemblance evaluation and iterative parameter optimization."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .config import (
    BackgroundPolarity,
    IterationRecord,
    QualityMetrics,
    RenderConfig,
)
from .mapper import HARSH_DENSE_CHARS


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Pearson correlation safely in [-1, 1], clamped to [0, 1] for scoring."""
    a_f = a.astype(np.float64).ravel()
    b_f = b.astype(np.float64).ravel()
    if a_f.size < 6:
        return 0.5
    sa = float(np.std(a_f))
    sb = float(np.std(b_f))
    if sa < 1e-6 or sb < 1e-6:
        return 0.0
    corr = float(np.corrcoef(a_f, b_f)[0, 1])
    if not np.isfinite(corr):
        return 0.0
    return float(np.clip(corr, 0.0, 1.0))


def evaluate_portrait(
    lines: List[str],
    target_lum: np.ndarray,
    rendered_lum: np.ndarray,
    grid_masks: Dict[str, np.ndarray],
    config: RenderConfig,
) -> QualityMetrics:
    """Evaluate likeness, eye clarity/separation/softness, contour, and smoothness."""
    rows, cols = target_lum.shape
    zeros = np.zeros((rows, cols), dtype=np.float32)

    face_m = grid_masks.get("face_oval", zeros)
    if np.any(face_m > 0.25):
        sel = face_m > 0.25
        resemblance = _safe_corr(target_lum[sel], rendered_lum[sel])
    else:
        resemblance = _safe_corr(target_lum, rendered_lum)

    # Eye resemblance inside both eye boxes.
    eye_m = np.maximum(grid_masks.get("left_eye", zeros), grid_masks.get("right_eye", zeros))
    if np.count_nonzero(eye_m > 0.2) >= 6:
        eye_res = _safe_corr(target_lum[eye_m > 0.2], rendered_lum[eye_m > 0.2])
    else:
        eye_res = resemblance

    # Eye separation score: bright bridge should remain distinctly brighter than dark eye centers.
    bridge_m = grid_masks.get("nose_bridge", zeros)
    if np.any(bridge_m > 0.25) and np.any(eye_m > 0.35):
        bridge_val = float(np.mean(rendered_lum[bridge_m > 0.25]))
        eye_dark = float(np.percentile(rendered_lum[eye_m > 0.35], 25))
        gap = bridge_val - eye_dark
        eye_sep = float(np.clip((gap + 0.02) / 0.26, 0.0, 1.0))
    else:
        eye_sep = 0.78

    # Harshness check around eye sockets (avoid hollow creepy dark spots/glare).
    socket_m = np.maximum(eye_m, grid_masks.get("eye_sockets", zeros))
    total_eye_cells = 0
    harsh_eye_cells = 0
    for r in range(rows):
        line = lines[r]
        for c in range(cols):
            if socket_m[r, c] > 0.30:
                total_eye_cells += 1
                if line[c] in HARSH_DENSE_CHARS:
                    harsh_eye_cells += 1
    harsh_ratio = (harsh_eye_cells / total_eye_cells) if total_eye_cells > 0 else 0.0
    # Lower harsh ratio => higher softness score.
    eye_softness = float(np.clip(1.0 - harsh_ratio * 2.2, 0.0, 1.0))

    # Eyebrow clarity (distinguishability vs forehead/surrounding skin).
    brow_m = np.maximum(grid_masks.get("left_brow", zeros), grid_masks.get("right_brow", zeros))
    skin_m = grid_masks.get("skin_smooth", zeros)
    if np.any(brow_m > 0.25) and np.any(skin_m > 0.25):
        brow_val = float(np.mean(rendered_lum[brow_m > 0.25]))
        skin_val = float(np.mean(rendered_lum[skin_m > 0.25]))
        brow_clarity = float(np.clip(abs(skin_val - brow_val) / 0.24, 0.0, 1.0))
    else:
        brow_clarity = 0.72

    # Face contour/jawline clarity.
    jaw_m = grid_masks.get("jawline", zeros)
    if np.any(jaw_m > 0.25):
        contour_clarity = _safe_corr(target_lum[jaw_m > 0.25], rendered_lum[jaw_m > 0.25])
    else:
        contour_clarity = resemblance

    # Skin smoothness (penalizes noisy jitter on cheeks/forehead).
    if np.count_nonzero(skin_m > 0.45) >= 12:
        diff_x = np.abs(rendered_lum[:, 1:] - rendered_lum[:, :-1])
        diff_y = np.abs(rendered_lum[1:, :] - rendered_lum[:-1, :])
        sx = skin_m[:, 1:] > 0.45
        sy = skin_m[1:, :] > 0.45
        avg_grad = 0.5 * (
            float(np.mean(diff_x[sx])) if np.any(sx) else 0.0
            + (float(np.mean(diff_y[sy])) if np.any(sy) else 0.0)
        )
        # Mild gradients (~0.05-0.09) are natural; large jumps (>0.18) look noisy.
        skin_smoothness = float(np.clip(1.0 - max(0.0, avg_grad - 0.055) / 0.16, 0.0, 1.0))
    else:
        skin_smoothness = 0.80

    # Dynamic range utilization (balanced, neither flat nor clipped).
    p5, p95 = np.percentile(rendered_lum, [5, 95])
    span = float(p95 - p5)
    # Ideal span ~0.68 - 0.90 for a rich soft portrait.
    if span < 0.68:
        dyn_util = float(np.clip(span / 0.68, 0.0, 1.0))
    else:
        dyn_util = float(np.clip(1.0 - max(0.0, span - 0.93) * 1.4, 0.72, 1.0))

    # Weighted composite score prioritizing identity, eyes, softness, and natural tones.
    overall = (
        0.28 * resemblance
        + 0.22 * eye_res
        + 0.12 * eye_sep
        + 0.11 * eye_softness
        + 0.07 * brow_clarity
        + 0.07 * contour_clarity
        + 0.07 * skin_smoothness
        + 0.06 * dyn_util
    ) * 100.0

    notes: List[str] = []
    if eye_res < 0.65:
        notes.append("Eyes could gain clarity with a wider width or Eye Detail Mode.")
    if eye_sep < 0.55:
        notes.append("Nasal bridge separation is soft; slightly lighter brightness helps.")
    if harsh_ratio > 0.18:
        notes.append("Consider softer ramp or lower contrast around eye sockets.")
    if dyn_util < 0.68:
        notes.append("Portrait contrast is gentle; slightly higher contrast may add depth.")
    if not notes:
        notes.append("Balanced facial resemblance, expressive eyes, and soft romantic shading.")

    return QualityMetrics(
        overall_score=float(round(overall, 2)),
        resemblance_corr=float(round(resemblance, 4)),
        eye_resemblance=float(round(eye_res, 4)),
        eye_separation_score=float(round(eye_sep, 4)),
        eye_softness_score=float(round(eye_softness, 4)),
        brow_clarity=float(round(brow_clarity, 4)),
        contour_clarity=float(round(contour_clarity, 4)),
        skin_smoothness=float(round(skin_smoothness, 4)),
        dynamic_range_util=float(round(dyn_util, 4)),
        harsh_eye_char_ratio=float(round(harsh_ratio, 4)),
        notes=notes,
    )


def build_candidate_configs(base: RenderConfig, max_iterations: int) -> List[Tuple[str, RenderConfig]]:
    """Build a small targeted sequence of refinement candidates around base config."""
    candidates: List[Tuple[str, RenderConfig]] = [
        ("baseline", base.clone()),
        (
            "soft-luminous",
            base.clone(
                contrast=min(1.22, base.contrast * 0.96),
                gamma=max(0.84, base.gamma * 0.94),
                eye_enhance=min(1.9, base.eye_enhance + 0.16),
                density=base.density * 1.03,
            ),
        ),
        (
            "sculpted-eyes",
            base.clone(
                contrast=min(1.26, base.contrast * 1.06),
                eye_enhance=min(2.0, base.eye_enhance + 0.28),
                edge_enhance=min(1.3, base.edge_enhance + 0.16),
                sharpness=min(0.95, base.sharpness + 0.12),
            ),
        ),
        (
            "balanced-rich",
            base.clone(
                contrast=min(1.24, base.contrast * 1.05),
                gamma=min(1.12, base.gamma * 1.03),
                density=base.density * (1.06 if base.background == BackgroundPolarity.DARK else 0.97),
                edge_enhance=max(0.28, base.edge_enhance * 0.88),
            ),
        ),
        (
            "velvet-portrait",
            base.clone(
                contrast=max(0.92, base.contrast * 0.94),
                gamma=max(0.86, base.gamma * 0.97),
                edge_enhance=max(0.22, base.edge_enhance * 0.72),
                denoise_strength=min(0.9, base.denoise_strength + 0.12),
                soft_shadow_floor=min(0.16, base.soft_shadow_floor + 0.025),
            ),
        ),
        (
            "crisp-identity",
            base.clone(
                contrast=min(1.28, base.contrast * 1.09),
                sharpness=min(0.95, base.sharpness + 0.18),
                eye_enhance=min(2.0, base.eye_enhance + 0.22),
                edge_enhance=min(1.25, base.edge_enhance + 0.10),
                density=base.density * 1.02,
            ),
        ),
    ]
    return candidates[: max(1, min(int(max_iterations), len(candidates)))]


def make_iteration_record(
    iteration: int,
    label: str,
    cfg: RenderConfig,
    metrics: QualityMetrics,
) -> IterationRecord:
    return IterationRecord(
        iteration=iteration,
        label=label,
        score=metrics.overall_score,
        contrast=round(cfg.contrast, 3),
        gamma=round(cfg.gamma, 3),
        eye_enhance=round(cfg.eye_enhance, 3),
        edge_enhance=round(cfg.edge_enhance, 3),
        density=round(cfg.density, 3),
        metrics=metrics,
    )
