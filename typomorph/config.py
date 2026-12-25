"""Configuration schema, presets, and JSON loader."""
import json
import os
from pathlib import Path
from typing import Any, Dict

W, H = 1080, 1920
MASTER_W, MASTER_H = 2160, 3840

PRESETS: Dict[str, Dict[str, Any]] = {
    "candlelit_gold": {
        "photo_clarity": 0.00,
        "text_boost": 1.32,
        "halation": 0.28,
        "halation_radius": 2.0,
        "ambient_shimmer": 0.08,
        "warmth": 0.36,
        "contrast": 1.24,
        "saturation": 1.18,
        "vignette_strength": 0.88,
        "motion_blur": True,
        "camera_roll": True,
        "max_roll_deg": 3.2,
        "bg_rgb": [8, 5, 2],
        "tint_rgb": [1.05, 0.96, 0.84],
        "light_motes": False,
        "color_pop_warm": False,
    },
    "velvet_noir": {
        "photo_clarity": 0.00,
        "text_boost": 1.36,
        "halation": 0.26,
        "halation_radius": 1.9,
        "ambient_shimmer": 0.07,
        "warmth": 0.50,
        "contrast": 1.28,
        "saturation": 1.06,
        "vignette_strength": 0.92,
        "motion_blur": True,
        "camera_roll": True,
        "max_roll_deg": 2.8,
        "bg_rgb": [6, 4, 3],
        "tint_rgb": [1.04, 0.94, 0.80],
        "light_motes": False,
        "color_pop_warm": False,
    },
    "rose_gold_dream": {
        "photo_clarity": 0.00,
        "text_boost": 1.30,
        "halation": 0.32,
        "halation_radius": 2.2,
        "ambient_shimmer": 0.09,
        "warmth": 0.44,
        "contrast": 1.20,
        "saturation": 1.16,
        "vignette_strength": 0.86,
        "motion_blur": True,
        "camera_roll": True,
        "max_roll_deg": 3.5,
        "bg_rgb": [10, 5, 6],
        "tint_rgb": [1.08, 0.90, 0.84],
        "light_motes": True,
        "color_pop_warm": False,
    },
    "midnight_silver": {
        "photo_clarity": 0.00,
        "text_boost": 1.34,
        "halation": 0.26,
        "halation_radius": 1.9,
        "ambient_shimmer": 0.08,
        "warmth": 0.72,
        "contrast": 1.26,
        "saturation": 1.22,
        "vignette_strength": 0.90,
        "motion_blur": True,
        "camera_roll": True,
        "max_roll_deg": 3.0,
        "bg_rgb": [5, 6, 11],
        "tint_rgb": [0.92, 0.96, 1.06],
        "light_motes": True,
        "color_pop_warm": True,
    },
    "vivid_hybrid": {
        "photo_clarity": 0.28,
        "text_boost": 1.08,
        "halation": 0.22,
        "halation_radius": 1.6,
        "ambient_shimmer": 0.09,
        "warmth": 0.24,
        "contrast": 1.18,
        "saturation": 1.18,
        "vignette_strength": 0.80,
        "motion_blur": True,
        "camera_roll": True,
        "max_roll_deg": 2.5,
        "bg_rgb": [8, 5, 2],
        "tint_rgb": [1.02, 0.98, 0.92],
        "light_motes": False,
        "color_pop_warm": False,
    },
}

DEFAULT_CONFIG: Dict[str, Any] = {
    "photo": "",
    "output": "",
    "duration": 30.0,
    "fps": 30,
    "preset": "candlelit_gold",
    "photo_clarity": None,
    "text_boost": None,
    "halation": None,
    "halation_radius": None,
    "ambient_shimmer": None,
    "warmth": None,
    "contrast": None,
    "saturation": None,
    "vignette_strength": None,
    "motion_blur": None,
    "camera_roll": None,
    "max_roll_deg": None,
    "bg_rgb": None,
    "tint_rgb": None,
    "light_motes": None,
    "color_pop_warm": None,
    "crf": 18,
    "maxrate": "14M",
    "audio": None,
    "audio_start": None,
    "audio_fade_in": 0.25,
    "audio_fade_out": 1.4,
    "captions": True,
    "intro1": "before 2026 ends,",
    "intro2": "he sent me this",
    "phrase": "I love you",
    "float_caption1": "one love, every language",
    "float_caption2": "until it became you",
    "cursor": True,
    "tooltip": True,
    "stops": None,
    "zoom_burst": 5.8,
    "end_pullback": True,
    "crop_y_bias": None,
    "auto_face": True,
}


def get_cache_dir() -> Path:
    env = os.environ.get("TYPOMORPH_CACHE_DIR")
    if env:
        p = Path(env)
    elif os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home())
        p = Path(base) / "typomorph" / "cache"
    else:
        p = Path.home() / ".cache" / "typomorph"
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_config(config_path: str | None = None, preset: str | None = None, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    if config_path:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg.update(json.load(f))

    preset_name = preset or cfg.get("preset") or "candlelit_gold"
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset '{preset_name}'. Available: {', '.join(PRESETS.keys())}")
    cfg["preset"] = preset_name

    for k, v in PRESETS[preset_name].items():
        if cfg.get(k) is None:
            cfg[k] = v

    if overrides:
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = v

    cfg["duration"] = max(5.0, min(30.0, float(cfg["duration"])))
    cfg["fps"] = 60 if int(cfg["fps"]) >= 50 else 30
    return cfg
