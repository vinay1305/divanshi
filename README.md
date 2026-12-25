# High-Resemblance Romantic ASCII Terminal Portrait Generator

A modular Python & computer-vision CLI tool that converts portrait photographs into expressive, soft, recognizable ASCII portraits rendered directly inside your terminal.

Designed with **facial resemblance and romantic, warm softness** as the top priorities — especially expressive eyes, eyelids, iris/pupil definition, natural catchlights, eyebrows, gentle smile lines, jawline contour, and flowing hair.

## Features

- **Facial Landmark Detection (`portrait_ascii/landmarks.py`)**
  - Uses **MediaPipe FaceLandmarker** (478 landmarks including dedicated iris contours 468–477) when installed with `models/face_landmarker.task`.
  - Automatically supports legacy `mediapipe.solutions.face_mesh` or falls back cleanly to **OpenCV Haar cascades** offline.
  - Builds soft feathered masks for face oval, eyes, eye apertures, irises, pupils, upper/lower eyelids, eye sockets, eyebrows, nasal bridge, nose contour, lips, lip line, jawline, smooth skin regions, and hair.
- **Dedicated Eye & Eyebrow Enhancement (`portrait_ascii/eye_enhancement.py`)**
  - Protects bright corneal catchlights so eyes look warm and alive.
  - Preserves sclera vs. iris vs. pupil tonal separation without creating hollow dark spots.
  - Lifts harsh eye-socket shadows and protects the bright nasal bridge so eyes never merge together.
  - Gently defines upper/lower eyelid curves, brow arches, nostril wings, lip parting line, and jawline contour.
- **Font-Calibrated Character Mapping (`portrait_ascii/mapper.py`)**
  - Empirically measures actual pixel ink coverage in a monospace font (`Consolas`, `Courier New`, `DejaVu Sans Mono`, etc.) so tonal transitions stay smooth and monotonic.
  - Uses subtle 4×4 ordered dithering on smooth skin planes only (suppressed inside eyes/brows/lips).
  - Avoids harsh/spiky glyphs (`@`, `%`, `#`, `▓`) inside delicate eye/socket zones.
  - Blends whisper-soft directional contour glyphs only when they agree with local brightness.
- **Iterative Optimization (`portrait_ascii/optimizer.py`)**
  - Evaluates resemblance correlation, eye resemblance, eye separation, eye softness, eyebrow clarity, contour clarity, skin smoothness, and dynamic range utilization.
  - Automatically tests targeted refinements (contrast, gamma, eye enhancement, edge balance, density, shadow lift) and selects the best balanced portrait.
- **Terminal Rendering & Exports (`portrait_ascii/renderer.py`)**
  - Monospace aligned output with automatic terminal-width clamping.
  - Color modes: `none`, `ansi_gray` (256-color grayscale), `true_color` (24-bit RGB), `warm_sepia` (romantic ivory/espresso).
  - Background polarity:
    - `--bg dark` *(default)*: Light glyphs on dark terminal — prevents inverted photo-negative faces!
    - `--bg light`: Dark ink glyphs on white background/paper (dark pixels → dense chars, bright pixels → light chars).
  - Exports: plain-text `.txt`, styled monospace `.html` preview, `.png` snapshot, and seamless looping `.gif` wind animation.
- **Smooth Romantic Wind Animation (`portrait_ascii/wind_animation.py`)**
  - Operates on the finished base ASCII portrait without regenerating the portrait each frame.
  - Uses multi-harmonic periodic sinusoidal waves (`sin(2π·k·t / loop_seconds)`) for mathematically **seamless looping** with zero jumps.
  - Locks **eyes, eyebrows, nose, and lips** completely stable (`0` glyph drift) while allowing anchored **hair strands** and dreamy **background** breeze motes to sway gracefully.
  - Uses ANSI cursor-home (`\x1b[H`) in-place updates with hidden cursor (no flashing full-screen clears), steady 24–30 FPS pacing, live **Space/P** pause/resume, **+/-** breeze control, and graceful **Q / Ctrl+C** exit.
- **Safety**: Never modifies or overwrites the original uploaded photograph.

## Project Structure

```text
.
├── main.py                      # CLI entry point
├── requirements.txt             # Python dependencies
├── models/
│   └── face_landmarker.task     # MediaPipe 478-landmark float16 model
├── portrait_ascii/
│   ├── __init__.py
│   ├── config.py                # Modes, presets, RenderConfig, dataclasses
│   ├── preprocessing.py         # Read-only loader, analysis, smart crop, soft tone pipeline
│   ├── landmarks.py             # MediaPipe / OpenCV Haar detection & soft semantic masks
│   ├── eye_enhancement.py       # Dedicated eye, iris, catchlight, brow & lip shaping
│   ├── mapper.py                # Font-calibrated ramps, regional mapping, contour glyphs
│   ├── optimizer.py             # Objective resemblance scoring & iterative refinement
│   ├── renderer.py              # ANSI terminal rendering & TXT / HTML / PNG exports
│   ├── wind_animation.py        # Continuous seamless wind simulation & GIF export
│   ├── pipeline.py              # End-to-end orchestration
│   └── cli.py                   # argparse CLI interface
└── samples/
    └── sample_portrait.jpg      # Sample studio portrait for testing
```

## Installation

Requires **Python 3.10+** (tested on Python 3.12).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download the MediaPipe FaceLandmarker model (for 478 landmarks + iris accuracy):

```powershell
New-Item -ItemType Directory -Force -Path models | Out-Null
Invoke-WebRequest `
  -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" `
  -OutFile "models\face_landmarker.task"
```

*(Optional: without the model file, the tool automatically falls back to OpenCV Haar cascades.)*

## Web Studio (Browser UI)

Upload any portrait directly in your browser with live controls, hold-to-peek original comparison, smooth 60 FPS wind animation, and instant TXT / HTML / PNG / Animated GIF downloads:

```powershell
.\.venv\Scripts\python.exe web_app.py
```

Then open **http://127.0.0.1:8765** in your browser.

## Rendering Modes

| Mode | Default Width | Description |
|---|---:|---|
| `portrait` | 100 | Balanced romantic portrait with soft graphite-like tonal shading. |
| `eye_detail` | 128 | Maximizes eye, iris, eyelid, catchlight, and eyebrow detail (+ optional zoomed study). |
| `high_res` | 160 | Fine tonal gradation with higher column resolution for maximum likeness. |
| `classic` | 100 | Classic printable ASCII ramp (` .,:;-=+*#%&8WM@`). |
| `extended` | 124 | Extended smooth punctuation + ASCII character set for richer subtle gradients. |

## Usage Examples

```powershell
# Default soft romantic portrait in terminal (dark background)
.\.venv\Scripts\python.exe main.py samples\sample_portrait.jpg --report

# Eye Detail Mode with zoomed-in eye & eyebrow study
.\.venv\Scripts\python.exe main.py samples\sample_portrait.jpg --mode eye_detail --show-eye-closeup

# High-Resolution True-Color portrait exported to PNG and HTML
.\.venv\Scripts\python.exe main.py samples\sample_portrait.jpg --mode high_res --color true_color --allow-wrap --export-png output\portrait_color.png --export-html output\portrait_color.html

# Romantic Warm Sepia terminal portrait
.\.venv\Scripts\python.exe main.py samples\sample_portrait.jpg --mode eye_detail --color warm_sepia

# Light-background / paper-friendly plain ASCII export
.\.venv\Scripts\python.exe main.py samples\sample_portrait.jpg --mode portrait --bg light --allow-wrap --output output\portrait_light.txt

# Generate all 5 modes at once into output/
.\.venv\Scripts\python.exe main.py samples\sample_portrait.jpg --all-modes --allow-wrap --output-dir output

# Continuous romantic wind animation in terminal (24 FPS, Space/P to pause, Q/Ctrl+C to exit)
.\.venv\Scripts\python.exe main.py samples\sample_portrait.jpg --mode eye_detail --color warm_sepia --animate

# Gentle breeze flowing left with custom strength and speed + seamless GIF export
.\.venv\Scripts\python.exe main.py samples\sample_portrait.jpg --mode portrait --color true_color --animate --fps 28 --wind-direction left --wind-strength 1.15 --export-gif output\portrait_breeze.gif
```

### Key Options

- `--mode {portrait,eye_detail,high_res,classic,extended}`
- `--width N`, `--height N`, `--char-aspect R`
- `--contrast F`, `--brightness F`, `--gamma F`, `--sharpness F`
- `--density F`, `--eye-enhance F`, `--edge-enhance F`, `--bg-fade F`
- `--color {none,ansi_gray,true_color,warm_sepia}`
- `--bg {dark,light}`
- `--ramp " .:-=+*#%@"` (custom ramp, automatically density-calibrated)
- `--no-crop`, `--level-head`, `--allow-no-face-fallback`
- `--no-optimize`, `--max-iterations N`, `--allow-wrap`
- `--output FILE.txt`, `--export-html FILE.html`, `--export-png FILE.png`, `--export-gif FILE.gif`
- `--animate`, `--fps N`, `--wind-strength F`, `--wind-speed F`, `--wind-direction {right,left}`, `--loop-seconds F`, `--duration F`
- `--no-particles`, `--no-shimmer`, `--no-alt-screen`
- `--report`, `--show-eye-closeup`, `--quiet`
