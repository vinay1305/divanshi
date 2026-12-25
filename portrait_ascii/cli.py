"""Command-line interface for the High-Resemblance Romantic ASCII Portrait Generator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from .config import (
    BackgroundPolarity,
    ColorMode,
    RenderMode,
    RenderResult,
    WindConfig,
    create_config_for_mode,
)
from .landmarks import FaceDetectionError
from .pipeline import generate_portrait
from .preprocessing import UnsupportedImageError
from .renderer import (
    enable_windows_ansi,
    export_html_preview,
    export_plain_text,
    export_png_snapshot,
)
from .wind_animation import WindAnimator


def _ensure_utf8_stdout() -> None:
    """Avoid UnicodeEncodeError on legacy Windows cp1252 consoles."""
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _print_report(result: RenderResult) -> None:
    ia = result.image_analysis
    fa = result.face_analysis
    qm = result.metrics
    cfg = result.config

    print("\n" + "=" * 72)
    print(f"Portrait Report | Mode: {cfg.mode.value} | Grid: {result.width_chars}x{result.height_chars} chars | Bg: {cfg.background.value}")
    print("-" * 72)
    print(
        f"Image : {ia.width}x{ia.height} ({ia.color_mode}, aspect {ia.aspect_ratio:.2f}) | "
        f"Exposure: {ia.exposure_label} (lum={ia.mean_luminance:.2f}, std={ia.contrast_std:.2f}, sharp={ia.sharpness_laplacian:.0f})"
    )
    print(
        f"Face  : detected={fa.detected} | backend={fa.backend} | count={fa.face_count} | "
        f"iris_landmarks={fa.has_iris_landmarks} | roll={fa.roll_angle_deg:+.1f} deg | "
        f"inter_eye={fa.inter_eye_distance:.1f}px ({fa.eye_region_ratio:.2f}x face_w)"
    )
    if fa.warnings:
        for w in fa.warnings:
            print(f"  Note: {w}")
    print(
        f"Score : {qm.overall_score:.1f}/100 | "
        f"Resemblance={qm.resemblance_corr:.3f} | Eyes={qm.eye_resemblance:.3f} | "
        f"EyeSep={qm.eye_separation_score:.3f} | EyeSoft={qm.eye_softness_score:.3f} | "
        f"Brows={qm.brow_clarity:.3f} | Contour={qm.contour_clarity:.3f} | "
        f"Smooth={qm.skin_smoothness:.3f} | DynRange={qm.dynamic_range_util:.3f}"
    )
    if len(result.optimization_history) > 1:
        print("Optimization iterations:")
        for rec in result.optimization_history:
            marker = "  *" if (
                abs(rec.contrast - cfg.contrast) < 1e-3
                and abs(rec.gamma - cfg.gamma) < 1e-3
                and abs(rec.eye_enhance - cfg.eye_enhance) < 1e-3
                and abs(rec.score - qm.overall_score) < 1e-2
            ) else "   "
            print(
                f"{marker} #{rec.iteration} {rec.label:<16} score={rec.score:5.1f}  "
                f"(contrast={rec.contrast:.2f}, gamma={rec.gamma:.2f}, "
                f"eye={rec.eye_enhance:.2f}, edge={rec.edge_enhance:.2f}, density={rec.density:.2f})"
            )
    for note in qm.notes:
        print(f"Quality note: {note}")
    print("=" * 72 + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="portrait-ascii",
        description=(
            "Convert a portrait photograph into a high-resemblance, soft, romantic "
            "ASCII portrait directly in the terminal."
        ),
    )
    parser.add_argument("image", help="Path to the input portrait photograph.")
    parser.add_argument(
        "--mode",
        choices=[m.value for m in RenderMode],
        default=RenderMode.PORTRAIT.value,
        help="Rendering mode preset (default: portrait).",
    )
    parser.add_argument("--width", type=int, default=None, help="Terminal width in columns.")
    parser.add_argument("--height", type=int, default=None, help="Optional fixed height in rows.")
    parser.add_argument(
        "--char-aspect",
        type=float,
        default=None,
        help="Monospace cell width/height aspect ratio (default: 0.50).",
    )
    parser.add_argument("--contrast", type=float, default=None, help="Contrast multiplier (e.g., 1.05).")
    parser.add_argument("--brightness", type=float, default=None, help="Additive brightness shift [-0.5..0.5].")
    parser.add_argument("--gamma", type=float, default=None, help="Gamma tone curve (default ~0.96).")
    parser.add_argument("--sharpness", type=float, default=None, help="Unsharp mask strength (default ~0.45).")
    parser.add_argument("--density", type=float, default=None, help="Character density multiplier (default 1.0).")
    parser.add_argument(
        "--eye-enhance",
        type=float,
        default=None,
        help="Dedicated eye/eyebrow detail enhancement strength [0.0..2.2].",
    )
    parser.add_argument(
        "--edge-enhance",
        type=float,
        default=None,
        help="Directional contour stroke strength [0.0..2.0].",
    )
    parser.add_argument(
        "--bg-fade",
        type=float,
        default=None,
        help="Softly quiet flat studio background around the portrait [0.0..1.0].",
    )
    parser.add_argument(
        "--ramp",
        type=str,
        default=None,
        help="Custom character ramp string (ordered automatically by ink coverage).",
    )
    parser.add_argument(
        "--color",
        choices=[c.value for c in ColorMode],
        default=ColorMode.NONE.value,
        help="Terminal color output mode (default: none).",
    )
    parser.add_argument(
        "--bg",
        choices=[b.value for b in BackgroundPolarity],
        default=BackgroundPolarity.DARK.value,
        help=(
            "Target background polarity: 'dark' for light text on dark terminals "
            "(prevents creepy inverted negative faces), 'light' for dark ink on white paper."
        ),
    )
    parser.add_argument(
        "--no-crop",
        action="store_true",
        help="Keep full original framing instead of smart portrait cropping.",
    )
    parser.add_argument(
        "--level-head",
        action="store_true",
        help="Gently level tilted head angles using eye-corner alignment.",
    )
    parser.add_argument(
        "--allow-no-face-fallback",
        action="store_true",
        help="Render the full image even if no face is detected.",
    )
    parser.add_argument(
        "--no-optimize",
        action="store_true",
        help="Skip iterative optimization and run a single fast pass.",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=6,
        help="Maximum optimization iterations (default: 6).",
    )
    parser.add_argument(
        "--allow-wrap",
        action="store_true",
        help="Do not clamp requested width to current terminal column width.",
    )
    parser.add_argument(
        "--show-eye-closeup",
        action="store_true",
        help="Also print a zoomed-in ASCII eye & eyebrow detail preview.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print portrait ASCII to stdout (useful when only exporting files).",
    )
    parser.add_argument("--output", type=str, default=None, help="Export plain-text ASCII to this .txt path.")
    parser.add_argument("--export-html", type=str, default=None, help="Export styled monospace HTML preview.")
    parser.add_argument("--export-png", type=str, default=None, help="Export monospace PNG snapshot.")
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print image diagnostics, landmark stats, quality metrics, and optimization history.",
    )
    parser.add_argument(
        "--all-modes",
        action="store_true",
        help="Generate and export all 5 rendering modes into --output-dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output",
        help="Directory used with --all-modes (default: output).",
    )
    wind_group = parser.add_argument_group("Wind Animation Options")
    wind_group.add_argument(
        "--animate",
        action="store_true",
        help="Play continuous, smooth, identity-preserving romantic wind animation in terminal.",
    )
    wind_group.add_argument(
        "--fps",
        type=int,
        default=24,
        help="Target animation frame rate (default: 24, recommended 24-30).",
    )
    wind_group.add_argument(
        "--wind-strength",
        type=float,
        default=1.0,
        help="Gentle breeze intensity [0.0..2.0] (default: 1.0).",
    )
    wind_group.add_argument(
        "--wind-speed",
        type=float,
        default=1.0,
        help="Wind speed multiplier (default: 1.0).",
    )
    wind_group.add_argument(
        "--wind-direction",
        choices=["right", "left"],
        default="right",
        help="Breeze flow direction across the portrait (default: right).",
    )
    wind_group.add_argument(
        "--loop-seconds",
        type=float,
        default=8.0,
        help="Seamless periodic loop length in seconds (default: 8.0).",
    )
    wind_group.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional auto-stop duration in seconds for live playback.",
    )
    wind_group.add_argument(
        "--no-particles",
        action="store_true",
        help="Disable delicate drifting background breeze motes.",
    )
    wind_group.add_argument(
        "--no-shimmer",
        action="store_true",
        help="Disable subtle tonal breeze shimmer on hair/background.",
    )
    wind_group.add_argument(
        "--no-alt-screen",
        action="store_true",
        help="Animate in the main terminal buffer instead of alternate screen.",
    )
    wind_group.add_argument(
        "--export-gif",
        type=str,
        default=None,
        help="Export one seamless loop of the animated portrait as a monospace GIF.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    _ensure_utf8_stdout()
    enable_windows_ansi()
    parser = build_parser()
    args = parser.parse_args(argv)

    overrides = dict(
        width=args.width,
        height=args.height,
        char_aspect=args.char_aspect,
        contrast=args.contrast,
        brightness=args.brightness,
        gamma=args.gamma,
        sharpness=args.sharpness,
        density=args.density,
        eye_enhance=args.eye_enhance,
        edge_enhance=args.edge_enhance,
        background_fade=args.bg_fade,
        custom_ramp=args.ramp,
        color_mode=ColorMode(args.color),
        background=BackgroundPolarity(args.bg),
        auto_crop=not args.no_crop,
        level_head_roll=args.level_head,
        allow_no_face_fallback=args.allow_no_face_fallback,
        optimize=not args.no_optimize,
        max_iterations=args.max_iterations,
        clamp_to_terminal=not args.allow_wrap,
    )

    try:
        if args.all_modes:
            out_dir = Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            stem = Path(args.image).stem
            for mode in RenderMode:
                cfg = create_config_for_mode(mode, **overrides)
                if args.allow_wrap:
                    cfg.clamp_to_terminal = False
                result = generate_portrait(args.image, cfg)
                txt_path = export_plain_text(result.plain_text, out_dir / f"{stem}_{mode.value}_{cfg.background.value}.txt")
                png_path = export_png_snapshot(
                    result.lines,
                    result.target_gray,
                    result.target_rgb,
                    result.config,
                    out_dir / f"{stem}_{mode.value}_{cfg.background.value}.png",
                )
                print(f"[{mode.value:<10}] {result.width_chars:3d}x{result.height_chars:<3d} | score={result.metrics.overall_score:5.1f} | {txt_path} | {png_path}")
                if args.report:
                    _print_report(result)
            return 0

        cfg = create_config_for_mode(args.mode, **overrides)
        result = generate_portrait(args.image, cfg)

        if args.output:
            saved = export_plain_text(result.plain_text, args.output)
            print(f"Saved plain-text portrait to: {saved}", file=sys.stderr)
        if args.export_html:
            saved = export_html_preview(
                result.lines,
                result.target_gray,
                result.target_rgb,
                result.config,
                args.export_html,
            )
            print(f"Saved HTML preview to: {saved}", file=sys.stderr)
        if args.export_png:
            saved = export_png_snapshot(
                result.lines,
                result.target_gray,
                result.target_rgb,
                result.config,
                args.export_png,
            )
            print(f"Saved PNG snapshot to: {saved}", file=sys.stderr)

        wind_cfg = WindConfig(
            enabled=bool(args.animate or args.export_gif),
            fps=args.fps,
            loop_seconds=args.loop_seconds,
            strength=args.wind_strength,
            speed=args.wind_speed,
            direction=args.wind_direction,
            breeze_particles=not args.no_particles,
            breathing_shimmer=not args.no_shimmer,
            use_alt_screen=not args.no_alt_screen,
            duration=args.duration,
        )
        if args.export_gif:
            animator = WindAnimator(result, wind_cfg)
            gif_path = animator.export_gif(args.export_gif, gif_fps=min(20, max(10, args.fps)))
            print(f"Saved animated wind GIF to: {gif_path}", file=sys.stderr)

        if args.animate:
            animator = WindAnimator(result, wind_cfg)
            animator.play_terminal(show_status=True)
            if args.report:
                _print_report(result)
            return 0

        if not args.quiet:
            print(result.ansi_text)
            if args.show_eye_closeup and result.eye_detail_preview:
                print("\n--- Eye & Eyebrow Detail Study ---")
                print("\n".join(result.eye_detail_preview))

        if args.report:
            _print_report(result)
        return 0

    except (FileNotFoundError, UnsupportedImageError, FaceDetectionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
