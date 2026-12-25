# typomorph

Face-aware 60-language typographic halftone portrait reel generator (9:16 vertical, 5–30s).

Renders portraits composed strictly from dense dual-weave multilingual typography (`photo_clarity = 0.0`) with optical halation, OpenCV YuNet 5-point facial landmark detection, sub-pixel affine camera rotation and zoom, and automatic vocal-chorus audio slicing from YouTube, YouTube Music, or local files.

## Previews

![TypoMorph Preset Previews](examples/preview_showcase.jpg)

Sample 15.2s vertical renders (`1080x1920 @ 30fps`) generated from [`examples/sample_portrait.jpg`](examples/sample_portrait.jpg):

- **Candlelit Gold** — [`examples/demo_candlelit_gold.mp4`](examples/demo_candlelit_gold.mp4)
- **Rose Gold Dream** — [`examples/demo_rose_gold_dream.mp4`](examples/demo_rose_gold_dream.mp4)
- **Midnight Silver** — [`examples/demo_midnight_silver.mp4`](examples/demo_midnight_silver.mp4)

## Requirements

- Python 3.10+
- `ffmpeg` and `ffprobe` on `PATH`
- Python packages: `pillow`, `numpy`, `yt-dlp`, `opencv-python-headless` (on Termux: `pkg install x11-repo opencv-python`)

## Install

**Windows (CMD / PowerShell):**
```bat
git clone https://github.com/official-Arvind/typomorph.git typomorph
cd typomorph
scripts\install_windows.bat
```

**Android (Termux):**
```bash
git clone https://github.com/official-Arvind/typomorph.git typomorph
cd typomorph
bash scripts/install_termux.sh
```

**Linux / macOS:**
```bash
pip install -r requirements.txt
pip install -e .
```

## Usage

Render a 30-second reel with automatic face detection and a YouTube / YouTube Music link (or `ytsearch:` query):
```bash
typomorph render \
  --photo portrait.jpg \
  --audio "https://music.youtube.com/watch?v=VIDEO_ID" \
  --preset candlelit_gold \
  --duration 30 \
  -o output.mp4
```

Use a bundled preset config:
```bash
typomorph render --config presets/velvet_noir.json --photo portrait.jpg --audio song.mp3 -o out.mp4
```

Inspect detected facial landmarks and auto-generated camera choreography as JSON:
```bash
typomorph detect --photo portrait.jpg --duration 30
```

Render a single JPEG frame in ~2–5 seconds before committing to a full render:
```bash
typomorph preview --photo portrait.jpg --preset midnight_silver --time 7.2 -o preview.jpg
```

## Presets

- `candlelit_gold` — Warm espresso-black halftone, natural skin/accent preservation
- `velvet_noir` — High-contrast monochrome-amber halftone (pairs well with `--no-captions --no-cursor`)
- `rose_gold_dream` — Blush rose-gold tint with subtle parallax bokeh motes
- `midnight_silver` — Obsidian-silver typography with warm rose-lip color pop
- `vivid_hybrid` — Blended portrait underlay (`0.28`) + fine typography

## AI Agent Control

See [`AGENT.md`](AGENT.md) for JSON schema discovery (`typomorph schema`), structured `--json` output, and single-frame preview loops.
