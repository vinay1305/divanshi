"""Smooth, romantic, identity-preserving continuous wind animation engine.

Operates on a completed base ASCII portrait (`RenderResult`) without
re-running face detection or regenerating the portrait every frame.

Key guarantees:
1. Strict facial identity preservation:
   - Eyes, eyelids, irises, catchlights, and eyebrows are locked stable.
   - Nose, lips, and core face contour stay anchored and recognizable.
   - Facial cheeks/forehead receive only whisper-subtle tonal breathing.
2. Natural anchored hair motion:
   - Hair roots near the scalp/face stay softly anchored while outer locks
     and cascading ends sway smoothly in multi-harmonic traveling waves.
3. Seamless periodic looping:
   - Every wave uses integer harmonics of (2 * pi * phase / loop_seconds),
     so the end of a cycle joins back to the beginning with zero jump.
4. Flicker-free terminal rendering:
   - Uses ANSI cursor-home (`\\x1b[H`) and single-buffered frame writes
     with hidden cursor (no full-screen clears per frame).
   - Supports Space/P pause & resume and graceful Ctrl+C / Q exit.
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import BackgroundPolarity, ColorMode, RenderConfig, RenderResult, WindConfig
from .mapper import find_monospace_font, get_ramp
from .renderer import _ansi_gray_code, _warm_sepia_rgb, enable_windows_ansi


# ---------------------------------------------------------------------------
# Non-blocking cross-platform keyboard helper (for Space/P pause, Q exit)
# ---------------------------------------------------------------------------

class _KeyPoller:
    """Minimal non-blocking single-key poller with graceful terminal restore."""

    def __init__(self) -> None:
        self._is_win = os.name == "nt"
        self._posix_fd: Optional[int] = None
        self._old_attrs = None
        self._active = False

    def __enter__(self) -> "_KeyPoller":
        if not sys.stdin.isatty():
            return self
        if self._is_win:
            self._active = True
            return self
        try:
            import termios
            import tty

            fd = sys.stdin.fileno()
            self._posix_fd = fd
            self._old_attrs = termios.tcgetattr(fd)
            tty.setcbreak(fd)
            self._active = True
        except Exception:
            self._active = False
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._is_win and self._active and self._old_attrs is not None and self._posix_fd is not None:
            try:
                import termios

                termios.tcsetattr(self._posix_fd, termios.TCSADRAIN, self._old_attrs)
            except Exception:
                pass
        self._active = False

    def poll(self) -> Optional[str]:
        if not self._active:
            return None
        if self._is_win:
            try:
                import msvcrt

                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ("\x00", "\xe0") and msvcrt.kbhit():
                        msvcrt.getwch()  # consume arrow prefix
                        return None
                    return ch
            except Exception:
                return None
            return None
        try:
            import select

            ready, _, _ = select.select([sys.stdin], [], [], 0.0)
            if ready:
                return sys.stdin.read(1)
        except Exception:
            return None
        return None


# ---------------------------------------------------------------------------
# Wind displacement field & animation engine
# ---------------------------------------------------------------------------

@dataclass
class _BreezeParticle:
    row_norm: float  # [0, 1) base vertical position
    col_offset: float  # [0, 1) initial horizontal phase
    speed_harm: int  # integer harmonic so particle loops seamlessly!
    amp_rows: float  # gentle vertical bobbing in rows
    wave_phase: float
    glyph: str
    brightness: float  # [0.22..0.60] subtle airy sparkle


class WindAnimator:
    """Animates a base ASCII portrait with smooth, continuous romantic wind waves."""

    def __init__(self, result: RenderResult, wind_config: Optional[WindConfig] = None) -> None:
        self.result = result
        self.render_cfg: RenderConfig = result.config
        self.wind_cfg: WindConfig = wind_config or WindConfig(enabled=True)

        self.rows = result.height_chars
        self.cols = result.width_chars
        self.dir_sign = 1.0 if self.wind_cfg.direction.lower() != "left" else -1.0

        # Base character grid (immutable reference — never degraded across frames!)
        self.base_chars = np.array(
            [list(line.ljust(self.cols)[: self.cols]) for line in result.lines],
            dtype="<U1",
        )
        self.base_lum = result.target_gray.astype(np.float32)
        self.base_rgb = result.target_rgb.astype(np.float32)

        # Calibrated ramp for ultra-subtle shimmer on hair/background/cheeks only.
        self.ramp, self.ramp_d = get_ramp(self.render_cfg)
        self._ramp_char_to_idx = {ch: i for i, ch in enumerate(self.ramp)}
        self._ramp_arr = np.array(list(self.ramp), dtype="<U1")

        # Fast precomputed base-character ramp index matrix (-1 for non-ramp chars).
        idx_map = np.full((self.rows, self.cols), -1, dtype=np.int16)
        for ch, i in self._ramp_char_to_idx.items():
            idx_map[self.base_chars == ch] = i
        self.base_char_idx = idx_map

        # Precompute ANSI 256-gray / warm-sepia escape string LUTs for effortless 30+ FPS.
        self._ansi_gray_lut = [f"\x1b[38;5;{c}m" for c in range(256)]
        self._sepia_lut: List[str] = []
        bg_dark = self.render_cfg.background == BackgroundPolarity.DARK
        for i in range(256):
            lum = i / 255.0
            disp = 0.16 + 0.84 * lum if bg_dark else 0.04 + 0.68 * lum
            rr, gg, bb = _warm_sepia_rgb(disp, self.render_cfg.background)
            self._sepia_lut.append(f"\x1b[38;2;{rr};{gg};{bb}m")

        # Build normalized coordinate grids.
        yy, xx = np.mgrid[0 : self.rows, 0 : self.cols].astype(np.float32)
        self.yy = yy
        self.xx = xx
        self.ny = yy / max(float(self.rows - 1), 1.0)
        self.nx = xx / max(float(self.cols - 1), 1.0)

        # Precompute semantic protection & motion weight maps once.
        self._build_motion_maps()
        self._build_particles()

    def _build_motion_maps(self) -> None:
        """Compute smooth region weights that lock facial identity while freeing hair & breeze."""
        masks = self.result.grid_masks or {}
        zeros = np.zeros((self.rows, self.cols), dtype=np.float32)

        face_oval = masks.get("face_oval", zeros)
        left_eye = masks.get("left_eye", zeros)
        right_eye = masks.get("right_eye", zeros)
        eye_sockets = masks.get("eye_sockets", zeros)
        left_brow = masks.get("left_brow", zeros)
        right_brow = masks.get("right_brow", zeros)
        nose = masks.get("nose", zeros)
        nose_bridge = masks.get("nose_bridge", zeros)
        lips = masks.get("lips", zeros)
        jawline = masks.get("jawline", zeros)
        hair = masks.get("hair", zeros)

        # Core identity lock: eyes, eyebrows, nose bridge, nose, lips stay rock-solid!
        eyes_and_brows = np.maximum.reduce([left_eye, right_eye, left_brow, right_brow, eye_sockets * 0.85])
        # Gently feather locks slightly outward so no hard seam appears around features.
        eyes_and_brows_soft = np.clip(cv2.GaussianBlur(eyes_and_brows, (0, 0), sigmaX=1.15), 0.0, 1.0)
        nose_lips_soft = np.clip(
            cv2.GaussianBlur(np.maximum.reduce([nose, nose_bridge, lips]), (0, 0), sigmaX=1.0),
            0.0,
            1.0,
        )
        face_soft = np.clip(cv2.GaussianBlur(face_oval, (0, 0), sigmaX=1.4), 0.0, 1.0)
        jaw_soft = np.clip(cv2.GaussianBlur(jawline, (0, 0), sigmaX=1.0), 0.0, 1.0)

        # Hard boolean lock mask: characters in these cells NEVER shift or scramble!
        self.eye_lock_mask = eyes_and_brows > 0.14
        self.feature_lock_mask = (
            self.eye_lock_mask
            | (nose > 0.25)
            | (nose_bridge > 0.28)
            | (lips > 0.22)
        )
        # Keep jawline/face silhouette virtually anchored for consistent proportions.
        self.face_lock_mask = self.feature_lock_mask | (jawline > 0.35) | (face_oval > 0.55)

        # Compute distance from the face oval so hair roots stay anchored near the scalp
        # and forehead while outer locks & lower lengths flow more gracefully in the wind!
        if np.any(face_oval > 0.25):
            # Signed-ish outward factor from face center + vertical length cascade.
            ys_f, xs_f = np.where(face_oval > 0.25)
            fcx = float(np.mean(xs_f)) / max(float(self.cols - 1), 1.0)
            fcy = float(np.mean(ys_f)) / max(float(self.rows - 1), 1.0)
            f_top = float(np.min(ys_f)) / max(float(self.rows - 1), 1.0)
            f_h = max(0.18, float(np.max(ys_f) - np.min(ys_f)) / max(float(self.rows - 1), 1.0))

            # Hair roots near top-center stay gentle; sides & lower cascades flow freely.
            dist_from_face_center = np.hypot((self.nx - fcx) * 1.15, (self.ny - fcy) * 0.85)
            scalp_anchor = np.clip((self.ny - (f_top - 0.10 * f_h)) / (0.85 * f_h), 0.0, 1.0)
            side_free = np.clip((np.abs(self.nx - fcx) - 0.12) / 0.26, 0.0, 1.0)
            hair_sway = np.clip(0.28 + 0.52 * scalp_anchor + 0.42 * side_free, 0.20, 1.15)
            outer_factor = np.clip((dist_from_face_center - 0.16) / 0.32, 0.0, 1.0)
        else:
            hair_sway = np.clip(0.35 + 0.65 * self.ny, 0.25, 1.0)
            outer_factor = np.ones((self.rows, self.cols), dtype=np.float32) * 0.7

        # Region-based displacement amplitude weight map (0.0 = completely stable, ~1.15 = airy breeze).
        # - Background: 1.00 - 1.25 (gentle dreamy flowing waves)
        # - Hair: 0.35 - 1.00 (noticeable silky breeze, anchored near roots)
        # - Face / cheeks / forehead: 0.00 - 0.08 (barely perceptible living feel)
        # - Eyes / brows / nose / lips: 0.00 (completely stable!)
        bg_weight = (1.0 - np.clip(np.maximum(face_soft, hair * 0.90), 0.0, 1.0)) * (0.75 + 0.45 * outer_factor)
        hair_weight = hair * (1.0 - face_soft * 0.92) * hair_sway * 0.92
        weight = np.maximum(bg_weight, hair_weight)

        # Strongly suppress displacement inside face oval, jaw, nose, lips, eyes, and brows.
        weight *= (1.0 - 0.94 * face_soft)
        weight *= (1.0 - 0.90 * jaw_soft)
        weight *= (1.0 - 1.00 * nose_lips_soft)
        weight *= (1.0 - 1.00 * eyes_and_brows_soft)

        self.disp_weight = cv2.GaussianBlur(np.clip(weight, 0.0, 1.25), (0, 0), sigmaX=1.35)
        # Strictly zero out inside locked eyes/features after blur.
        self.disp_weight[self.feature_lock_mask] = 0.0

        # Smooth tonal breathing shimmer weight (very subtle on cheeks/forehead, zero on eyes!).
        shimmer_w = (1.0 - eyes_and_brows_soft) * (1.0 - 0.92 * nose_lips_soft)
        shimmer_w *= np.where(face_soft > 0.3, 0.28, 0.85)
        shimmer_w[self.eye_lock_mask] = 0.0
        self.shimmer_weight = cv2.GaussianBlur(np.clip(shimmer_w, 0.0, 1.0), (0, 0), sigmaX=1.1)
        self.shimmer_weight[self.eye_lock_mask] = 0.0

        # Gentle hair shimmer mask (gives silky light catching wind-swept hair).
        self.hair_mask = np.clip(hair * (1.0 - face_soft * 0.88), 0.0, 1.0)
        # Strict particle-exclusion zone so drifting breeze motes NEVER cross the face/eyes.
        guard = np.maximum.reduce([face_soft, eyes_and_brows_soft, nose_lips_soft])
        self.particle_allow_mask = guard < 0.16

        # Precompute subtle vertical cascade weight for hair ends.
        self.hair_vert_weight = np.clip(self.hair_mask * hair_sway * 0.65, 0.0, 0.85)
        self.hair_vert_weight[self.face_lock_mask] = 0.0

    def _build_particles(self) -> None:
        """Create deterministic, softly spaced background breeze motes that loop cleanly."""
        self.particles: List[_BreezeParticle] = []
        if not self.wind_cfg.breeze_particles:
            return

        rng = np.random.default_rng(42)  # deterministic, peaceful distribution
        # Scale count lightly with portrait width so density always looks airy & poetic.
        count = max(12, min(32, self.cols // 4))
        glyphs = ("·", ".", "'", "`") if self.render_cfg.ramp_name == "extended" else (".", "'", "`", ",")
        for idx in range(count):
            row_norm = float((idx + 0.35 + rng.uniform(-0.22, 0.22)) / count)
            col_offset = float(rng.uniform(0.0, 1.0))
            speed_harm = int(rng.choice([1, 1, 2]))  # integer harmonics guarantee seamless loop!
            amp_rows = float(rng.uniform(0.45, 1.35))
            wave_phase = float(rng.uniform(0.0, 2.0 * math.pi))
            glyph = str(glyphs[idx % len(glyphs)])
            brightness = float(rng.uniform(0.28, 0.56))
            self.particles.append(
                _BreezeParticle(
                    row_norm=np.clip(row_norm, 0.03, 0.97),
                    col_offset=col_offset,
                    speed_harm=speed_harm,
                    amp_rows=amp_rows,
                    wave_phase=wave_phase,
                    glyph=glyph,
                    brightness=brightness,
                )
            )

    def _compute_displacement(self, phase: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute smooth periodic wind field (dx_cols, dy_rows, breeze_glow) for phase in [0, 2pi)."""
        strength = float(np.clip(self.wind_cfg.strength, 0.0, 2.2))
        s = self.dir_sign

        # Multi-harmonic traveling sinusoidal waves (all integer multiples of `phase`
        # => 100% seamless loop with zero jump at t == loop_seconds!).
        # Wave 1: broad romantic rolling swell flowing smoothly across the frame.
        w1 = np.sin(phase - s * self.nx * 5.2 + self.ny * 2.4)
        # Wave 2: gentler secondary ripple creating organic cascading hair flow.
        w2 = np.sin(2.0 * phase - s * self.nx * 9.0 - self.ny * 4.2 + 1.1)
        # Wave 3: delicate gust envelope (slowly breathes in & out over one loop).
        gust = 0.72 + 0.28 * np.sin(phase + 0.6)

        # Horizontal displacement (in character columns):
        # Hair/outer strands sway ~0.9 to ~2.4 chars at default strength=1.0;
        # face interior ~0.00 chars; eyes literally 0.00 chars.
        dx_raw = (0.68 * w1 + 0.32 * w2) * gust * (1.85 * strength)
        # Add a gentle directional wind lean on outer hair/background.
        lean = s * (0.45 * strength) * (0.55 + 0.45 * np.sin(phase - self.ny * 2.0))
        dx = (dx_raw + lean) * self.disp_weight

        # Vertical displacement (softer low-frequency lift in hair ends & background).
        v_wave = np.sin(phase + s * self.nx * 3.8 + self.ny * 3.0 + 0.9)
        v_wave2 = np.cos(2.0 * phase - s * self.nx * 5.4 + self.ny * 2.1)
        dy = (0.65 * v_wave + 0.35 * v_wave2) * gust * (0.52 * strength) * np.maximum(
            self.hair_vert_weight, self.disp_weight * 0.32
        )

        # Soft traveling shimmer glow (used to let hair catch silky light in the breeze).
        glow = (
            0.55 * np.sin(phase - s * self.nx * 6.5 + self.ny * 3.2)
            + 0.45 * np.sin(2.0 * phase - s * self.nx * 10.5 - self.ny * 1.8)
        ) * gust

        return dx.astype(np.float32), dy.astype(np.float32), glow.astype(np.float32)

    def render_frame(self, t_seconds: float) -> Tuple[List[str], np.ndarray, np.ndarray]:
        """Compute one smooth animated frame at time `t_seconds`.

        Returns:
            (lines, frame_lum_float32, frame_rgb_uint8)
        """
        loop_s = max(1.0, float(self.wind_cfg.loop_seconds))
        phase = (2.0 * math.pi * (t_seconds * self.wind_cfg.speed) / loop_s) % (2.0 * math.pi)

        dx, dy, glow = self._compute_displacement(phase)

        # Inverse-mapping sample coordinates from the immutable base portrait.
        src_x = np.clip(self.xx - dx, 0.0, float(self.cols - 1))
        src_y = np.clip(self.yy - dy, 0.0, float(self.rows - 1))

        # 1. Smoothly interpolated luminance & RGB fields (zero flickering jumps!).
        frame_lum = cv2.remap(
            self.base_lum,
            src_x,
            src_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        frame_rgb = cv2.remap(
            self.base_rgb,
            src_x,
            src_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

        # 2. Gentle silky breathing shimmer across hair & background (tiny on cheeks, ZERO on eyes!).
        if self.wind_cfg.breathing_shimmer:
            strength = float(np.clip(self.wind_cfg.strength, 0.0, 2.0))
            shimmer_delta = glow * self.shimmer_weight * (0.042 * strength)
            # Slightly stronger light sheen across wind-swept hair strands.
            hair_sheen = np.maximum(glow, 0.0) * self.hair_mask * (0.032 * strength)
            if self.render_cfg.background == BackgroundPolarity.DARK:
                frame_lum = np.clip(frame_lum + shimmer_delta + hair_sheen, 0.0, 1.0)
                frame_rgb = np.clip(
                    frame_rgb + (shimmer_delta[:, :, None] + hair_sheen[:, :, None]) * 26.0,
                    0.0,
                    255.0,
                )
            else:
                frame_lum = np.clip(frame_lum - shimmer_delta * 0.65, 0.0, 1.0)

        # 3. Nearest-grid smooth character advection from the high-quality BASE ASCII matrix!
        #    (Preserves original artistically chosen glyphs — never re-generates noisy ASCII!)
        ix = np.clip(np.rint(src_x).astype(np.int32), 0, self.cols - 1)
        iy = np.clip(np.rint(src_y).astype(np.int32), 0, self.rows - 1)
        char_grid = self.base_chars[iy, ix].copy()

        # Subtle silky ±1-step character breath strictly on moving hair/background only
        # (never inside locked face, eyes, brows, nose, or lips!).
        if self.wind_cfg.breathing_shimmer and len(self.ramp) >= 12:
            ramp_len = len(self.ramp)
            shimmer_shift = np.clip(
                np.rint(glow * (0.65 * min(self.wind_cfg.strength, 1.6))).astype(np.int16),
                -1,
                1,
            )
            if self.render_cfg.background == BackgroundPolarity.LIGHT:
                shimmer_shift = -shimmer_shift
            adv_idx = self.base_char_idx[iy, ix]
            active_shimmer = (
                (~self.face_lock_mask)
                & (self.disp_weight > 0.25)
                & (shimmer_shift != 0)
                & (adv_idx > 0)
            )
            if np.any(active_shimmer):
                new_idx = np.clip(adv_idx[active_shimmer] + shimmer_shift[active_shimmer], 1, ramp_len - 1)
                char_grid[active_shimmer] = self._ramp_arr[new_idx]

        # 4. Enforce hard facial-identity lock: restore exact base glyphs & tone in eyes/features!
        char_grid[self.face_lock_mask] = self.base_chars[self.face_lock_mask]
        frame_lum[self.eye_lock_mask] = self.base_lum[self.eye_lock_mask]
        frame_rgb[self.eye_lock_mask] = self.base_rgb[self.eye_lock_mask]

        # 5. Add ultra-delicate drifting breeze motes strictly in open background cells.
        if self.wind_cfg.breeze_particles and self.particles:
            for p in self.particles:
                u = (p.col_offset + self.dir_sign * p.speed_harm * (phase / (2.0 * math.pi))) % 1.0
                c = int(round(u * (self.cols - 1)))
                r_float = p.row_norm * (self.rows - 1) + math.sin(phase * p.speed_harm + p.wave_phase) * p.amp_rows
                r = int(round(r_float))
                if not (0 <= r < self.rows and 0 <= c < self.cols):
                    continue
                if not self.particle_allow_mask[r, c]:
                    continue
                # Only place motes inside airy quiet cells so we never overwrite hair or face!
                if char_grid[r, c] in (" ", ".", "'", "`"):
                    char_grid[r, c] = p.glyph
                    if self.render_cfg.background == BackgroundPolarity.DARK:
                        frame_lum[r, c] = max(frame_lum[r, c], p.brightness)
                    else:
                        frame_lum[r, c] = min(frame_lum[r, c], 1.0 - p.brightness * 0.65)

        lines = ["".join(char_grid[r]) for r in range(self.rows)]
        return lines, frame_lum, np.clip(frame_rgb, 0, 255).astype(np.uint8)

    def format_terminal_frame(
        self,
        lines: List[str],
        frame_lum: np.ndarray,
        frame_rgb: np.ndarray,
    ) -> str:
        """Fast vectorized ANSI formatter tuned for smooth 24–30+ FPS terminal playback."""
        cfg = self.render_cfg
        if cfg.color_mode == ColorMode.NONE:
            return "\n".join(lines)

        out_rows: List[str] = []
        reset = "\x1b[0m"
        bg_dark = cfg.background == BackgroundPolarity.DARK

        if cfg.color_mode == ColorMode.ANSI_GRAY:
            disp = (0.22 + 0.78 * frame_lum) if bg_dark else (0.08 + 0.72 * frame_lum)
            codes = np.clip(np.rint(232.0 + np.clip(disp, 0.0, 1.0) * 23.0), 232, 255).astype(np.int32).tolist()
            lut = self._ansi_gray_lut
            for r, line in enumerate(lines):
                parts: List[str] = []
                last_code = -1
                code_row = codes[r]
                for c, ch in enumerate(line):
                    if ch == " ":
                        parts.append(" ")
                        continue
                    code = code_row[c]
                    if code != last_code:
                        parts.append(lut[code])
                        last_code = code
                    parts.append(ch)
                parts.append(reset)
                out_rows.append("".join(parts))
            return "\n".join(out_rows)

        if cfg.color_mode == ColorMode.WARM_SEPIA:
            q_lum = np.clip(np.rint(frame_lum * 255.0), 0, 255).astype(np.int32).tolist()
            lut = self._sepia_lut
            for r, line in enumerate(lines):
                parts = []
                last_code = -1
                q_row = q_lum[r]
                for c, ch in enumerate(line):
                    if ch == " ":
                        parts.append(" ")
                        continue
                    code = q_row[c]
                    if code != last_code:
                        parts.append(lut[code])
                        last_code = code
                    parts.append(ch)
                parts.append(reset)
                out_rows.append("".join(parts))
            return "\n".join(out_rows)

        # True color (quantized slightly in 4-step bins to cut ANSI escape overhead ~3x
        # with imperceptible color difference for silky-smooth 30+ FPS streaming!).
        rgb_f = frame_rgb.astype(np.float32)
        if bg_dark:
            rgb_f[:, :, 0] = rgb_f[:, :, 0] * 1.04 + 10.0
            rgb_f[:, :, 1] = rgb_f[:, :, 1] * 1.03 + 8.0
            rgb_f[:, :, 2] = rgb_f[:, :, 2] * 1.02 + 8.0
        else:
            rgb_f[:, :, 0] *= 0.78
            rgb_f[:, :, 1] *= 0.76
            rgb_f[:, :, 2] *= 0.74
        rgb_q = (np.clip(rgb_f, 0, 255).astype(np.int32) // 4) * 4
        rgb_list = rgb_q.tolist()
        for r, line in enumerate(lines):
            parts = []
            last_rgb = None
            row_rgb = rgb_list[r]
            for c, ch in enumerate(line):
                if ch == " ":
                    parts.append(" ")
                    continue
                rr, gg, bb = row_rgb[c]
                key = (rr << 16) | (gg << 8) | bb
                if key != last_rgb:
                    parts.append(f"\x1b[38;2;{rr};{gg};{bb}m")
                    last_rgb = key
                parts.append(ch)
            parts.append(reset)
            out_rows.append("".join(parts))

        return "\n".join(out_rows)

    def play_terminal(self, show_status: bool = True) -> int:
        """Play the continuous wind animation smoothly in place inside the terminal.

        Controls:
            Space / p : Pause or resume smoothly (phase-preserving)
            + / -     : Gently increase or decrease breeze strength
            q / Ctrl+C: Exit cleanly and restore terminal state
        """
        enable_windows_ansi()
        fps = max(10, min(60, int(self.wind_cfg.fps)))
        frame_dt = 1.0 / float(fps)
        use_alt = bool(self.wind_cfg.use_alt_screen and sys.stdout.isatty())
        paused = False
        elapsed_anim = 0.0
        frames_rendered = 0
        last_tick = time.perf_counter()
        wall_start = last_tick

        def _render_status(is_paused: bool) -> str:
            state = "PAUSED" if is_paused else f"BREEZE {self.wind_cfg.direction.upper()}"
            bar = (
                f"  [{state}] {fps} FPS · strength={self.wind_cfg.strength:.2f} · "
                f"Space/P: Pause  +/-: Breeze  Q/Ctrl+C: Exit"
            )
            return bar[: max(1, self.cols)].ljust(self.cols)

        try:
            if use_alt:
                sys.stdout.write("\x1b[?1049h")
            # Hide cursor & perform one initial clean home positioning (never clear every frame!).
            sys.stdout.write("\x1b[?25l\x1b[2J\x1b[H")
            sys.stdout.flush()

            with _KeyPoller() as keys:
                while True:
                    now = time.perf_counter()
                    dt = now - last_tick
                    last_tick = now
                    if not paused:
                        elapsed_anim += dt

                    # Handle live interactive controls.
                    key = keys.poll()
                    if key is not None:
                        low = key.lower()
                        if low in ("q", "\x03"):  # q or Ctrl+C
                            break
                        if low in (" ", "p"):
                            paused = not paused
                        elif key in ("+", "="):
                            self.wind_cfg.strength = min(2.0, round(self.wind_cfg.strength + 0.15, 2))
                        elif key in ("-", "_"):
                            self.wind_cfg.strength = max(0.0, round(self.wind_cfg.strength - 0.15, 2))

                    lines, frame_lum, frame_rgb = self.render_frame(elapsed_anim)
                    payload = self.format_terminal_frame(lines, frame_lum, frame_rgb)
                    if show_status:
                        status_line = _render_status(paused)
                        if self.render_cfg.color_mode != ColorMode.NONE:
                            status_line = f"\x1b[2m{status_line}\x1b[0m"
                        frame_out = f"\x1b[H{payload}\n{status_line}"
                    else:
                        frame_out = f"\x1b[H{payload}"

                    sys.stdout.write(frame_out)
                    sys.stdout.flush()
                    frames_rendered += 1

                    if self.wind_cfg.duration is not None and (now - wall_start) >= self.wind_cfg.duration:
                        break

                    # Precise pacing without busy-spinning CPU.
                    spent = time.perf_counter() - now
                    sleep_s = frame_dt - spent
                    if sleep_s > 0.001:
                        time.sleep(sleep_s)

        except KeyboardInterrupt:
            pass
        finally:
            # Always restore cursor visibility, colors, and main screen buffer cleanly.
            sys.stdout.write("\x1b[0m\x1b[?25h")
            if use_alt:
                sys.stdout.write("\x1b[?1049l")
            else:
                sys.stdout.write("\n")
            sys.stdout.flush()

        return frames_rendered

    def export_gif(
        self,
        output_path: str | Path,
        gif_fps: int = 16,
        font_size: int = 14,
    ) -> Path:
        """Export one complete seamless loop of the animated ASCII portrait as a GIF."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        font = find_monospace_font(size=font_size) or ImageFont.load_default()
        probe = Image.new("RGB", (64, 64))
        probe_draw = ImageDraw.Draw(probe)
        cell_w = max(6, int(round(probe_draw.textlength("M", font=font))))
        cell_h = max(10, int(round(font_size * 1.15)))

        pad_x, pad_y = 22, 18
        img_w = self.cols * cell_w + pad_x * 2
        img_h = self.rows * cell_h + pad_y * 2

        bg_dark = self.render_cfg.background == BackgroundPolarity.DARK
        bg_color = (20, 17, 16) if bg_dark else (248, 244, 238)
        default_fg = (238, 228, 218) if bg_dark else (42, 33, 30)

        loop_s = max(1.0, float(self.wind_cfg.loop_seconds))
        speed = max(0.1, float(self.wind_cfg.speed))
        effective_loop = loop_s / speed
        fps = max(8, min(25, int(gif_fps)))
        total_frames = max(16, int(round(effective_loop * fps)))
        frame_ms = max(40, int(round(1000.0 / fps)))

        frames: List[Image.Image] = []
        for idx in range(total_frames):
            t = (idx / float(total_frames)) * effective_loop
            lines, frame_lum, frame_rgb = self.render_frame(t)
            canvas = Image.new("RGB", (img_w, img_h), bg_color)
            draw = ImageDraw.Draw(canvas)

            if self.render_cfg.color_mode == ColorMode.NONE:
                for r, line in enumerate(lines):
                    draw.text((pad_x, pad_y + r * cell_h), line, fill=default_fg, font=font)
            else:
                for r, line in enumerate(lines):
                    y = pad_y + r * cell_h
                    for c, ch in enumerate(line):
                        if ch == " ":
                            continue
                        lum = float(frame_lum[r, c])
                        if self.render_cfg.color_mode == ColorMode.WARM_SEPIA:
                            disp = 0.16 + 0.84 * lum if bg_dark else 0.04 + 0.68 * lum
                            fg = _warm_sepia_rgb(disp, self.render_cfg.background)
                        elif self.render_cfg.color_mode == ColorMode.ANSI_GRAY:
                            disp = 0.22 + 0.78 * lum if bg_dark else 0.08 + 0.72 * lum
                            gv = int(round(np.clip(disp, 0.0, 1.0) * 255))
                            fg = (gv, gv, gv)
                        else:
                            rr, gg, bb = int(frame_rgb[r, c, 0]), int(frame_rgb[r, c, 1]), int(frame_rgb[r, c, 2])
                            if bg_dark:
                                fg = (min(255, int(rr * 1.04 + 10)), min(255, int(gg * 1.03 + 8)), min(255, int(bb * 1.02 + 8)))
                            else:
                                fg = (max(0, int(rr * 0.78)), max(0, int(gg * 0.76)), max(0, int(bb * 0.74)))
                        draw.text((pad_x + c * cell_w, y), ch, fill=fg, font=font)

            frames.append(canvas.convert("P", palette=Image.Palette.ADAPTIVE, colors=128))

        frames[0].save(
            path,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=frame_ms,
            loop=0,
            optimize=False,
        )
        return path
