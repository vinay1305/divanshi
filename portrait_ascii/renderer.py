"""Terminal output rendering (ANSI grayscale, true-color, warm sepia) and file exports.

Includes:
- Windows VT100 ANSI support initialization.
- Terminal width clamping to avoid unwanted wrapping.
- Plain-text (.txt), HTML preview (.html), and monospace PNG snapshot (.png) exports.
"""

from __future__ import annotations

import ctypes
import html
import os
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import BackgroundPolarity, ColorMode, RenderConfig
from .mapper import find_monospace_font


def enable_windows_ansi() -> bool:
    """Enable virtual terminal processing on Windows consoles when available."""
    if os.name != "nt":
        return True
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        if handle == 0 or handle == -1:
            return False
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))
    except Exception:
        return False


def clamp_width_to_terminal(requested_width: int, clamp: bool) -> int:
    """Clamp requested columns gently to current terminal width to avoid wrapping."""
    if not clamp:
        return max(24, requested_width)
    try:
        term_cols = shutil.get_terminal_size(fallback=(requested_width + 2, 40)).columns
    except OSError:
        return max(24, requested_width)
    # Only clamp when stdout is an interactive terminal with a sensible width.
    if os.isatty(1) and term_cols >= 32:
        return max(24, min(requested_width, term_cols - 1))
    return max(24, requested_width)


def _warm_sepia_rgb(lum: float, background: BackgroundPolarity) -> Tuple[int, int, int]:
    """Romantic warm ivory / rose-charcoal monochrome palette."""
    v = float(np.clip(lum, 0.0, 1.0))
    if background == BackgroundPolarity.DARK:
        # Deep espresso-charcoal shadows to warm ivory-peach highlights.
        r = int(round(36 + v * 212))
        g = int(round(28 + v * 194))
        b = int(round(26 + v * 176))
    else:
        # Soft espresso-brown ink on warm cream paper.
        r = int(round(46 + v * 198))
        g = int(round(34 + v * 198))
        b = int(round(30 + v * 192))
    return (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))


def _ansi_gray_code(lum: float) -> int:
    """Map luminance [0, 1] to xterm-256 grayscale ramp (232..255)."""
    v = float(np.clip(lum, 0.0, 1.0))
    if v < 0.04:
        return 232
    if v > 0.96:
        return 255
    return int(round(232 + v * 23))


def format_ansi_lines(
    lines: List[str],
    target_lum: np.ndarray,
    target_rgb: np.ndarray,
    config: RenderConfig,
) -> str:
    """Wrap ASCII characters in ANSI escape codes for grayscale, true-color, or sepia."""
    if config.color_mode == ColorMode.NONE:
        return "\n".join(lines)

    rows = len(lines)
    cols = target_lum.shape[1]
    out_rows: List[str] = []
    reset = "\x1b[0m"

    for r in range(rows):
        line = lines[r]
        parts: List[str] = []
        last_code: Optional[str] = None
        for c in range(min(cols, len(line))):
            ch = line[c]
            lum = float(target_lum[r, c])
            if config.color_mode == ColorMode.ANSI_GRAY:
                # Keep characters softly legible on the chosen background polarity.
                disp_lum = 0.22 + 0.78 * lum if config.background == BackgroundPolarity.DARK else 0.08 + 0.72 * lum
                code = f"\x1b[38;5;{_ansi_gray_code(disp_lum)}m"
            elif config.color_mode == ColorMode.WARM_SEPIA:
                disp_lum = 0.16 + 0.84 * lum if config.background == BackgroundPolarity.DARK else 0.04 + 0.68 * lum
                rr, gg, bb = _warm_sepia_rgb(disp_lum, config.background)
                code = f"\x1b[38;2;{rr};{gg};{bb}m"
            else:
                # True color: preserve warm skin tones, hazel eyes, soft lips, hair sheen.
                rr, gg, bb = [int(v) for v in target_rgb[r, c]]
                if config.background == BackgroundPolarity.DARK:
                    # Subtle brightness lift so dark hair/eyes retain gentle color richness.
                    rr = int(min(255, rr * 1.04 + 10))
                    gg = int(min(255, gg * 1.03 + 8))
                    bb = int(min(255, bb * 1.02 + 8))
                else:
                    # Softly deepen inks so colored letters stay crisp on white paper.
                    rr = int(max(0, rr * 0.78))
                    gg = int(max(0, gg * 0.76))
                    bb = int(max(0, bb * 0.74))
                code = f"\x1b[38;2;{rr};{gg};{bb}m"

            if code != last_code:
                parts.append(code)
                last_code = code
            parts.append(ch)
        parts.append(reset)
        out_rows.append("".join(parts))

    return "\n".join(out_rows)


def export_plain_text(plain_text: str, output_path: str | Path) -> Path:
    """Save plain monospaced ASCII portrait to a UTF-8 text file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(plain_text + "\n", encoding="utf-8")
    return path


def export_html_preview(
    lines: List[str],
    target_lum: np.ndarray,
    target_rgb: np.ndarray,
    config: RenderConfig,
    output_path: str | Path,
    title: str = "Romantic ASCII Portrait",
) -> Path:
    """Export an HTML monospace preview card matching terminal alignment and colors."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    bg_hex = "#141110" if config.background == BackgroundPolarity.DARK else "#f7f3ed"
    fg_hex = "#efe5dc" if config.background == BackgroundPolarity.DARK else "#2c221f"
    rows_html: List[str] = []

    for r, line in enumerate(lines):
        if config.color_mode == ColorMode.NONE:
            rows_html.append(html.escape(line))
            continue
        spans: List[str] = []
        for c, ch in enumerate(line):
            lum = float(target_lum[r, c])
            if config.color_mode == ColorMode.WARM_SEPIA:
                disp = 0.16 + 0.84 * lum if config.background == BackgroundPolarity.DARK else 0.04 + 0.68 * lum
                rr, gg, bb = _warm_sepia_rgb(disp, config.background)
            elif config.color_mode == ColorMode.ANSI_GRAY:
                disp = 0.22 + 0.78 * lum if config.background == BackgroundPolarity.DARK else 0.08 + 0.72 * lum
                g_val = int(round(np.clip(disp, 0.0, 1.0) * 255))
                rr, gg, bb = g_val, g_val, g_val
            else:
                rr, gg, bb = [int(v) for v in target_rgb[r, c]]
                if config.background == BackgroundPolarity.DARK:
                    rr = int(min(255, rr * 1.04 + 10))
                    gg = int(min(255, gg * 1.03 + 8))
                    bb = int(min(255, bb * 1.02 + 8))
                else:
                    rr = int(max(0, rr * 0.78))
                    gg = int(max(0, gg * 0.76))
                    bb = int(max(0, bb * 0.74))
            spans.append(f'<span style="color:rgb({rr},{gg},{bb})">{html.escape(ch)}</span>')
        rows_html.append("".join(spans))

    body_pre = "\n".join(rows_html)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  body {{
    margin: 0;
    padding: 28px;
    background: {bg_hex};
    color: {fg_hex};
    display: flex;
    justify-content: center;
    align-items: center;
    min-height: 100vh;
    box-sizing: border-box;
  }}
  pre {{
    margin: 0;
    font-family: Consolas, "Courier New", "DejaVu Sans Mono", monospace;
    font-size: 11px;
    line-height: 1.08;
    letter-spacing: 0;
    white-space: pre;
    padding: 22px 26px;
    border-radius: 12px;
    background: {bg_hex};
    box-shadow: 0 18px 50px rgba(0, 0, 0, 0.25);
  }}
</style>
</head>
<body>
<pre>{body_pre}</pre>
</body>
</html>
"""
    path.write_text(doc, encoding="utf-8")
    return path


def export_png_snapshot(
    lines: List[str],
    target_lum: np.ndarray,
    target_rgb: np.ndarray,
    config: RenderConfig,
    output_path: str | Path,
    font_size: int = 16,
) -> Path:
    """Render the ASCII portrait onto a crisp monospace PNG image for viewing/sharing."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    font = find_monospace_font(size=font_size)
    if font is None:
        font = ImageFont.load_default()

    # Measure exact monospace advance width & natural line height.
    probe = Image.new("RGB", (64, 64))
    probe_draw = ImageDraw.Draw(probe)
    bbox_m = probe_draw.textbbox((0, 0), "M", font=font)
    cell_w = max(6, int(round(probe_draw.textlength("M", font=font))))
    cell_h = max(10, int(round(font_size * 1.15))) if font_size >= 10 else max(10, bbox_m[3] - bbox_m[1] + 2)

    rows = len(lines)
    cols = max((len(line) for line in lines), default=1)
    pad_x, pad_y = 28, 24
    img_w = cols * cell_w + pad_x * 2
    img_h = rows * cell_h + pad_y * 2

    if config.background == BackgroundPolarity.DARK:
        bg_color = (20, 17, 16)
        default_fg = (238, 228, 218)
    else:
        bg_color = (248, 244, 238)
        default_fg = (42, 33, 30)

    canvas = Image.new("RGB", (img_w, img_h), bg_color)
    draw = ImageDraw.Draw(canvas)

    if config.color_mode == ColorMode.NONE:
        for r, line in enumerate(lines):
            draw.text((pad_x, pad_y + r * cell_h), line, fill=default_fg, font=font)
    else:
        for r, line in enumerate(lines):
            y = pad_y + r * cell_h
            for c, ch in enumerate(line):
                if ch == " ":
                    continue
                x = pad_x + c * cell_w
                lum = float(target_lum[r, c])
                if config.color_mode == ColorMode.WARM_SEPIA:
                    disp = 0.16 + 0.84 * lum if config.background == BackgroundPolarity.DARK else 0.04 + 0.68 * lum
                    fg = _warm_sepia_rgb(disp, config.background)
                elif config.color_mode == ColorMode.ANSI_GRAY:
                    disp = 0.22 + 0.78 * lum if config.background == BackgroundPolarity.DARK else 0.08 + 0.72 * lum
                    g_val = int(round(np.clip(disp, 0.0, 1.0) * 255))
                    fg = (g_val, g_val, g_val)
                else:
                    rr, gg, bb = [int(v) for v in target_rgb[r, c]]
                    if config.background == BackgroundPolarity.DARK:
                        fg = (
                            int(min(255, rr * 1.04 + 10)),
                            int(min(255, gg * 1.03 + 8)),
                            int(min(255, bb * 1.02 + 8)),
                        )
                    else:
                        fg = (
                            int(max(0, rr * 0.78)),
                            int(max(0, gg * 0.76)),
                            int(max(0, bb * 0.74)),
                        )
                draw.text((x, y), ch, fill=fg, font=font)

    canvas.save(path, format="PNG")
    return path
