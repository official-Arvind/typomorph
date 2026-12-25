"""Command-line interface for humans and AI agents (Antigravity, Claude, Gemini, scripts)."""
import argparse
import json
import sys

from .config import DEFAULT_CONFIG, PRESETS, get_cache_dir, load_config
from .face import build_auto_stops
from .mosaic import crop_to_9x16_face_aware
from .renderer import render_video


def _add_common_render_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--photo", help="Input portrait image path")
    p.add_argument("-o", "--output", help="Output file path (.mp4 for render, .jpg for preview)")
    p.add_argument("--config", help="JSON config file (CLI flags override JSON values)")
    p.add_argument("--preset", choices=list(PRESETS.keys()), help="Color & lighting preset")
    p.add_argument("--duration", type=float, help="Duration in seconds (5..30, default 30)")
    p.add_argument("--fps", type=int, choices=[30, 60], help="Frame rate (30 or 60)")
    p.add_argument("--audio", help="YouTube/YT Music URL, local audio/video file, or 'none'")
    p.add_argument("--audio-start", type=float, help="Manual audio start second (default: auto vocal chorus)")
    p.add_argument("--photo-clarity", type=float, help="Flat underlay 0.0..0.5 (0.0 = pure text)")
    p.add_argument("--text-boost", type=float, help="Text luminance boost")
    p.add_argument("--halation", type=float, help="Optical text glow bloom 0.0..0.7")
    p.add_argument("--warmth", type=float, help="Color grade blend 0.0..1.0")
    p.add_argument("--contrast", type=float, help="Contrast multiplier")
    p.add_argument("--saturation", type=float, help="Saturation multiplier")
    p.add_argument("--max-roll", type=float, dest="max_roll_deg", help="Max camera roll in degrees")
    p.add_argument("--crf", type=int, help="H.264 CRF quality (default 18)")
    p.add_argument("--phrase", help="Opening hero phrase (default: 'I love you')")
    p.add_argument("--intro1", help="Opening caption line 1")
    p.add_argument("--intro2", help="Opening caption line 2")
    p.add_argument("--float-caption1", help="Pull-out caption")
    p.add_argument("--float-caption2", help="Portrait reveal caption")
    p.add_argument("--stops-json", help="Custom JSON array of camera stops")
    p.add_argument("--no-captions", action="store_true", help="Disable all floating text")
    p.add_argument("--no-cursor", action="store_true", help="Disable touch cursor & glow")
    p.add_argument("--no-tooltip", action="store_true", help="Disable language pill")
    p.add_argument("--no-roll", action="store_true", help="Disable smooth camera rotation")
    p.add_argument("--no-motion-blur", action="store_true", help="Disable swoop shutter blur")
    p.add_argument("--no-end-pullback", action="store_true", help="Skip final full-portrait pullback")
    p.add_argument("--json", action="store_true", dest="json_out", help="Print machine-readable JSON result")


def _extract_overrides(args: argparse.Namespace) -> dict:
    ov = {}
    for k in (
        "photo", "output", "duration", "fps", "audio", "audio_start",
        "photo_clarity", "text_boost", "halation", "warmth", "contrast",
        "saturation", "max_roll_deg", "crf", "phrase", "intro1", "intro2",
        "float_caption1", "float_caption2",
    ):
        val = getattr(args, k, None)
        if val is not None:
            ov[k] = val
    if getattr(args, "no_captions", False): ov["captions"] = False
    if getattr(args, "no_cursor", False): ov["cursor"] = False
    if getattr(args, "no_tooltip", False): ov["tooltip"] = False
    if getattr(args, "no_roll", False): ov["camera_roll"] = False
    if getattr(args, "no_motion_blur", False): ov["motion_blur"] = False
    if getattr(args, "no_end_pullback", False): ov["end_pullback"] = False
    if getattr(args, "stops_json", None): ov["stops"] = json.loads(args.stops_json)
    return ov


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="typomorph", description="Typographic halftone portrait reel generator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_render = sub.add_parser("render", help="Render a 5-30s vertical 9:16 typographic reel")
    _add_common_render_flags(p_render)

    p_prev = sub.add_parser("preview", help="Render a single JPEG frame at --time for fast inspection")
    _add_common_render_flags(p_prev)
    p_prev.add_argument("--time", type=float, default=7.0, help="Timestamp in seconds (default 7.0)")

    p_det = sub.add_parser("detect", help="Detect face landmarks & preview auto-generated camera stops as JSON")
    p_det.add_argument("--photo", required=True, help="Input portrait image path")
    p_det.add_argument("--duration", type=float, default=30.0, help="Target duration for auto stops")
    p_det.add_argument("--preset", default="candlelit_gold", choices=list(PRESETS.keys()))

    sub.add_parser("presets", help="List available presets")
    sub.add_parser("schema", help="Print complete JSON config schema for AI agents")

    args = parser.parse_args(argv)

    if args.cmd == "presets":
        print(json.dumps(PRESETS, indent=2))
        return

    if args.cmd == "schema":
        print(json.dumps({
            "defaults": DEFAULT_CONFIG,
            "presets": list(PRESETS.keys()),
            "cache_dir": str(get_cache_dir()),
            "last_render_config": str(get_cache_dir() / "last_render.json"),
        }, indent=2))
        return

    if args.cmd == "detect":
        cfg = load_config(preset=args.preset, overrides={"photo": args.photo, "duration": args.duration})
        _, face = crop_to_9x16_face_aware(args.photo, cfg)
        stops = build_auto_stops(face, cfg["duration"], cfg)
        print(json.dumps({"face": face, "auto_stops": stops}, indent=2))
        return

    cfg = load_config(config_path=args.config, preset=args.preset, overrides=_extract_overrides(args))

    if args.cmd == "preview":
        res = render_video(cfg, preview_time=args.time, preview_out=cfg.get("output") or None)
        if args.json_out:
            print(json.dumps(res, indent=2))
        else:
            print(f"[+] Preview saved -> {res['output']} ({res['elapsed_sec']}s, face={res['face']['backend']})")
        return

    if args.cmd == "render":
        res = render_video(cfg)
        if args.json_out:
            print(json.dumps(res, indent=2))
        return
