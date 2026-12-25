"""Local web studio server for the High-Resemblance Romantic ASCII Portrait Generator.

Uses Python's built-in ThreadingHTTPServer (zero extra web dependencies) and
reuses the exact `portrait_ascii` computer-vision pipeline, MediaPipe 478-point
landmarks, eye enhancement, optimizer, and seamless wind animation engine.

Run:
    .venv/Scripts/python.exe web_app.py
Then open http://127.0.0.1:8765 in your browser.
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import mimetypes
import os
import re
import tempfile
import threading
import traceback
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import unquote, urlparse

import numpy as np

from portrait_ascii import (
    ColorMode,
    RenderMode,
    WindAnimator,
    WindConfig,
    create_config_for_mode,
    generate_portrait,
)
from portrait_ascii.config import BackgroundPolarity, RenderResult
from portrait_ascii.landmarks import FaceDetectionError
from portrait_ascii.mapper import get_ramp
from portrait_ascii.preprocessing import SUPPORTED_EXTENSIONS, UnsupportedImageError
from portrait_ascii.renderer import export_html_preview, export_png_snapshot

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
SAMPLES_DIR = ROOT_DIR / "samples"
MAX_UPLOAD_BYTES = 18 * 1024 * 1024  # 18 MB
# Serialize heavy CV/MediaPipe jobs to keep peak RAM safely inside 512 MB free containers.
_PIPELINE_LOCK = threading.Lock()


def _b64_u8(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr.astype(np.uint8)).tobytes()).decode("ascii")


def _safe_float(val: Any, default: float, lo: float, hi: float) -> float:
    try:
        num = float(val)
        if not np.isfinite(num):
            return default
        return float(np.clip(num, lo, hi))
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        return int(np.clip(int(round(float(val))), lo, hi))
    except (TypeError, ValueError):
        return default


def _decode_data_url(data_url: str) -> Tuple[bytes, str]:
    """Decode a base64 image data URL into raw bytes and a safe file extension."""
    match = re.match(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", data_url.strip(), re.DOTALL)
    if not match:
        raise UnsupportedImageError("Invalid image payload. Please upload a valid photo file.")
    mime = match.group(1).lower()
    raw_b64 = match.group(2)
    if len(raw_b64) > (MAX_UPLOAD_BYTES * 4 // 3) + 1024:
        raise UnsupportedImageError("Image file is too large. Please keep uploads under 18 MB.")
    try:
        raw = base64.b64decode(raw_b64, validate=False)
    except Exception as exc:
        raise UnsupportedImageError(f"Could not decode uploaded image data: {exc}") from exc
    ext_map = {
        "image/jpeg": ".jpg",
        "image/jpg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
        "image/bmp": ".bmp",
        "image/tiff": ".tif",
    }
    ext = ext_map.get(mime)
    if ext is None:
        raise UnsupportedImageError(f"Unsupported image format '{mime}'. Use JPG, PNG, WebP, BMP, or TIFF.")
    return raw, ext


def _build_config_from_payload(payload: Dict[str, Any]):
    mode_str = str(payload.get("mode", "eye_detail")).lower()
    if mode_str not in {m.value for m in RenderMode}:
        mode_str = "eye_detail"

    color_str = str(payload.get("color_mode", "true_color")).lower()
    if color_str not in {c.value for c in ColorMode}:
        color_str = "true_color"

    bg_str = str(payload.get("background", "dark")).lower()
    bg = BackgroundPolarity.LIGHT if bg_str == "light" else BackgroundPolarity.DARK

    # Start from mode preset, then apply explicit UI controls cleanly.
    cfg = create_config_for_mode(
        mode_str,
        width=_safe_int(payload.get("width"), 128, 48, 200),
        contrast=_safe_float(payload.get("contrast"), 1.05, 0.55, 1.85),
        brightness=_safe_float(payload.get("brightness"), 0.0, -0.35, 0.35),
        gamma=_safe_float(payload.get("gamma"), 1.0, 0.55, 1.85),
        sharpness=_safe_float(payload.get("sharpness"), 0.55, 0.0, 1.5),
        eye_enhance=_safe_float(payload.get("eye_enhance"), 1.45, 0.0, 2.2),
        edge_enhance=_safe_float(payload.get("edge_enhance"), 0.24, 0.0, 1.5),
        background_fade=_safe_float(payload.get("bg_fade"), 0.88, 0.0, 1.0),
        color_mode=ColorMode(color_str),
        background=bg,
        optimize=bool(payload.get("optimize", False)),
        max_iterations=_safe_int(payload.get("max_iterations"), 3, 1, 6),
        level_head_roll=bool(payload.get("level_head", False)),
        auto_crop=bool(payload.get("auto_crop", True)),
        allow_no_face_fallback=bool(payload.get("allow_no_face_fallback", False)),
        clamp_to_terminal=False,
    )
    return cfg


def _run_pipeline_from_payload(payload: Dict[str, Any]) -> RenderResult:
    cfg = _build_config_from_payload(payload)
    image_data = payload.get("image_data")
    sample_name = payload.get("sample_name")

    if sample_name:
        safe_name = Path(str(sample_name)).name
        sample_path = SAMPLES_DIR / safe_name
        if not sample_path.is_file() or sample_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise FileNotFoundError(f"Sample image not found: {safe_name}")
        with _PIPELINE_LOCK:
            return generate_portrait(sample_path, cfg)

    if not image_data or not isinstance(image_data, str):
        raise UnsupportedImageError("Please upload an image or pick a sample portrait.")

    raw_bytes, ext = _decode_data_url(image_data)
    tmp_path: Optional[Path] = None
    try:
        # Downscale huge phone uploads (e.g. 4000x3000) to max 1280px side before CV
        # processing so cloud free-tier containers (512 MB RAM) stay fast & stable.
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(raw_bytes)) as img_raw:
            img = ImageOps.exif_transpose(img_raw)
            if max(img.size) > 1280:
                img.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            out_fmt = "PNG" if ext == ".png" else "JPEG"
            save_ext = ".png" if out_fmt == "PNG" else ".jpg"
            buf = io.BytesIO()
            if out_fmt == "JPEG" and img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            img.save(buf, format=out_fmt, quality=92 if out_fmt == "JPEG" else None)
            processed_bytes = buf.getvalue()
        with tempfile.NamedTemporaryFile(suffix=save_ext, delete=False) as tmp:
            tmp.write(processed_bytes)
            tmp_path = Path(tmp.name)
        with _PIPELINE_LOCK:
            return generate_portrait(tmp_path, cfg)
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        gc.collect()


def _serialize_result(result: RenderResult) -> Dict[str, Any]:
    """Serialize RenderResult + precomputed WindAnimator masks for 60 FPS browser rendering."""
    anim = WindAnimator(result, WindConfig(enabled=True))
    ramp, _ = get_ramp(result.config)

    # Compact uint8 arrays for fast zero-copy TypedArray decoding in JS.
    lum_u8 = np.clip(np.rint(result.target_gray * 255.0), 0, 255).astype(np.uint8)
    rgb_u8 = np.clip(result.target_rgb, 0, 255).astype(np.uint8)
    disp_u8 = np.clip(np.rint((anim.disp_weight / 1.25) * 255.0), 0, 255).astype(np.uint8)
    shimmer_u8 = np.clip(np.rint(anim.shimmer_weight * 255.0), 0, 255).astype(np.uint8)
    hair_u8 = np.clip(np.rint(anim.hair_mask * 255.0), 0, 255).astype(np.uint8)
    hair_v_u8 = np.clip(np.rint(anim.hair_vert_weight * 255.0), 0, 255).astype(np.uint8)

    # Bit-packed lock/allow flags: bit0=eye_lock, bit1=face_lock, bit2=particle_allow
    flags = np.zeros((result.height_chars, result.width_chars), dtype=np.uint8)
    flags[anim.eye_lock_mask] |= 1
    flags[anim.face_lock_mask] |= 2
    flags[anim.particle_allow_mask] |= 4

    # Compact base char index into ramp (-1 encoded as 255).
    idx_u8 = np.where(anim.base_char_idx >= 0, anim.base_char_idx, 255).astype(np.uint8)

    return {
        "cols": result.width_chars,
        "rows": result.height_chars,
        "mode": result.config.mode.value,
        "color_mode": result.config.color_mode.value,
        "background": result.config.background.value,
        "ramp": ramp,
        "lines": result.lines,
        "plain_text": result.plain_text,
        "lum_b64": _b64_u8(lum_u8),
        "rgb_b64": _b64_u8(rgb_u8),
        "disp_b64": _b64_u8(disp_u8),
        "shimmer_b64": _b64_u8(shimmer_u8),
        "hair_b64": _b64_u8(hair_u8),
        "hair_v_b64": _b64_u8(hair_v_u8),
        "flags_b64": _b64_u8(flags),
        "char_idx_b64": _b64_u8(idx_u8),
        "applied_config": {
            "width": result.config.width,
            "contrast": round(result.config.contrast, 3),
            "brightness": round(result.config.brightness, 3),
            "gamma": round(result.config.gamma, 3),
            "sharpness": round(result.config.sharpness, 3),
            "eye_enhance": round(result.config.eye_enhance, 3),
            "edge_enhance": round(result.config.edge_enhance, 3),
            "bg_fade": round(result.config.background_fade, 3),
        },
        "image_analysis": asdict(result.image_analysis),
        "face_analysis": {
            "detected": result.face_analysis.detected,
            "backend": result.face_analysis.backend,
            "face_count": result.face_analysis.face_count,
            "has_iris_landmarks": result.face_analysis.has_iris_landmarks,
            "roll_angle_deg": round(result.face_analysis.roll_angle_deg, 1),
            "inter_eye_distance": round(result.face_analysis.inter_eye_distance, 1),
            "eye_region_ratio": round(result.face_analysis.eye_region_ratio, 2),
            "warnings": result.face_analysis.warnings,
        },
        "metrics": asdict(result.metrics),
    }


def _list_samples():
    items = []
    if SAMPLES_DIR.is_dir():
        for p in sorted(SAMPLES_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                items.append({
                    "name": p.name,
                    "label": p.stem.replace("_", " ").title(),
                    "url": f"/api/sample/{p.name}",
                })
    return items


class StudioRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        # Keep console output tidy.
        pass

    def _send_bytes(
        self,
        data: bytes,
        content_type: str,
        status: int = 200,
        filename: Optional[str] = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, obj: Dict[str, Any], status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status=status)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > (MAX_UPLOAD_BYTES * 2):
            raise UnsupportedImageError("Request payload is empty or exceeds the maximum allowed size.")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        if path in ("/", "/index.html"):
            index_path = WEB_DIR / "index.html"
            if not index_path.is_file():
                self._send_json({"error": "Frontend file web/index.html is missing."}, status=404)
                return
            self._send_bytes(index_path.read_bytes(), "text/html; charset=utf-8")
            return

        if path == "/api/health":
            self._send_json({"status": "ok"})
            return

        if path == "/api/samples":
            self._send_json({"samples": _list_samples()})
            return

        if path.startswith("/api/sample/"):
            name = Path(path.removeprefix("/api/sample/")).name
            sample_path = SAMPLES_DIR / name
            if not sample_path.is_file() or sample_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                self._send_json({"error": "Sample not found."}, status=404)
                return
            mime, _ = mimetypes.guess_type(sample_path.name)
            self._send_bytes(sample_path.read_bytes(), mime or "image/jpeg")
            return

        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            payload = self._read_json()

            if path == "/api/generate":
                result = _run_pipeline_from_payload(payload)
                self._send_json(_serialize_result(result))
                return

            if path == "/api/export-png":
                result = _run_pipeline_from_payload(payload)
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                        tmp_path = Path(tmp.name)
                    export_png_snapshot(
                        result.lines,
                        result.target_gray,
                        result.target_rgb,
                        result.config,
                        tmp_path,
                        font_size=14,
                    )
                    self._send_bytes(
                        tmp_path.read_bytes(),
                        "image/png",
                        filename=f"ascii_portrait_{result.config.mode.value}.png",
                    )
                finally:
                    if tmp_path is not None and tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
                return

            if path == "/api/export-html":
                result = _run_pipeline_from_payload(payload)
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tmp:
                        tmp_path = Path(tmp.name)
                    export_html_preview(
                        result.lines,
                        result.target_gray,
                        result.target_rgb,
                        result.config,
                        tmp_path,
                    )
                    self._send_bytes(
                        tmp_path.read_bytes(),
                        "text/html; charset=utf-8",
                        filename=f"ascii_portrait_{result.config.mode.value}.html",
                    )
                finally:
                    if tmp_path is not None and tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
                return

            if path == "/api/export-gif":
                result = _run_pipeline_from_payload(payload)
                wind_cfg = WindConfig(
                    enabled=True,
                    fps=_safe_int(payload.get("fps"), 12, 8, 16),
                    loop_seconds=_safe_float(payload.get("loop_seconds"), 5.0, 2.0, 8.0),
                    strength=_safe_float(payload.get("wind_strength"), 1.0, 0.0, 2.0),
                    speed=_safe_float(payload.get("wind_speed"), 1.0, 0.3, 2.5),
                    direction="left" if str(payload.get("wind_direction", "right")).lower() == "left" else "right",
                    breeze_particles=bool(payload.get("breeze_particles", True)),
                    breathing_shimmer=bool(payload.get("breathing_shimmer", True)),
                )
                animator = WindAnimator(result, wind_cfg)
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as tmp:
                        tmp_path = Path(tmp.name)
                    with _PIPELINE_LOCK:
                        animator.export_gif(tmp_path, gif_fps=wind_cfg.fps, font_size=10)
                    self._send_bytes(
                        tmp_path.read_bytes(),
                        "image/gif",
                        filename=f"ascii_portrait_wind_{result.config.mode.value}.gif",
                    )
                finally:
                    if tmp_path is not None and tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
                    gc.collect()
                return

            self._send_json({"error": "Unknown API endpoint."}, status=404)

        except (FileNotFoundError, UnsupportedImageError, FaceDetectionError) as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON request body."}, status=HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            traceback.print_exc()
            self._send_json({"error": f"Server error: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioRequestHandler)


def main() -> int:
    default_port = int(os.environ.get("PORT", "8765"))
    default_host = os.environ.get("HOST", "127.0.0.1")
    parser = argparse.ArgumentParser(description="Run the Romantic ASCII Portrait Web Studio.")
    parser.add_argument("--host", default=default_host, help="Host interface (default: 127.0.0.1, or HOST env).")
    parser.add_argument("--port", type=int, default=default_port, help="Port number (default: 8765, or PORT env).")
    args = parser.parse_args()

    server = create_server(args.host, args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"Romantic ASCII Portrait Studio running at {url}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down cleanly.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
