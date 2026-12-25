# typomorph — Agent Control Specification

All commands support structured JSON output and non-interactive execution on Windows CMD, Linux, macOS, and Termux.

## Discovery
```bash
typomorph schema
typomorph presets
```

## Fast Edit Loop
1. Detect face landmarks & auto stops:
   ```bash
   typomorph detect --photo <path> --duration 30
   ```
2. Preview a key timestamp (~2–5s after first mask cache):
   ```bash
   typomorph preview --photo <path> --preset candlelit_gold --time 7.2 -o preview.jpg --json
   ```
3. Render final video (5–30s, 30 or 60 fps, local audio or YouTube/YT Music URL):
   ```bash
   typomorph render \
     --photo <path> \
     --audio "https://music.youtube.com/watch?v=..." \
     --duration 30 --fps 30 --preset candlelit_gold \
     -o out.mp4 --json
   ```
4. Iterate from the saved sidecar config (`last_render.json` path returned by `typomorph schema`):
   ```bash
   typomorph render --config <cache_dir>/last_render.json --warmth 0.5 --no-captions -o out_v2.mp4 --json
   ```

## Camera Stop Schema (`stops` in JSON or `--stops-json`)
Each stop glides smoothly from `(x, y, zoom, roll)` to `(to_x, to_y, to_zoom, to_roll)`:
```json
[
  {"x": 0.45, "y": 0.30, "zoom": 3.5, "roll": -2.0, "to_x": 0.65, "to_y": 0.31, "to_zoom": 3.7, "to_roll": 2.0, "weight": 1.3, "label": null}
]
```
