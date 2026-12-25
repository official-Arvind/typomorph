"""Cross-platform font discovery for Android/Termux, Windows, macOS, and Linux."""
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import ImageFont

_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
_RESOLVED_PATHS: Dict[str, str] = {}

CANDIDATES: Dict[str, List[str]] = {
    "serif": [
        "/system/fonts/NotoSerif-Regular.ttf",
        "C:/Windows/Fonts/georgia.ttf",
        "C:/Windows/Fonts/times.ttf",
        "/System/Library/Fonts/Supplemental/Georgia.ttf",
        "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    ],
    "serif_bold": [
        "/system/fonts/NotoSerif-Bold.ttf",
        "C:/Windows/Fonts/georgiab.ttf",
        "C:/Windows/Fonts/timesbd.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    ],
    "serif_italic": [
        "/system/fonts/NotoSerif-Italic.ttf",
        "C:/Windows/Fonts/georgiai.ttf",
        "C:/Windows/Fonts/timesi.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Italic.ttf",
        "/usr/share/fonts/truetype/noto/NotoSerif-Italic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Italic.ttf",
    ],
    "latin": [
        "/system/fonts/NotoSerif-Bold.ttf",
        "C:/Windows/Fonts/georgiab.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSerif-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    ],
    "devanagari": [
        "/system/fonts/NotoSerifDevanagari-VF.ttf",
        "/system/fonts/NotoSansDevanagari-VF.ttf",
        "C:/Windows/Fonts/NirmalaB.ttf",
        "C:/Windows/Fonts/Nirmala.ttf",
        "/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    ],
    "cjk": [
        "/system/fonts/NotoSerifCJK-Regular.ttc",
        "/system/fonts/NotoSansCJK-Regular.ttc",
        "C:/Windows/Fonts/YuGothB.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/malgunbd.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ],
    "arabic": [
        "/system/fonts/NotoNaskhArabic-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        "/System/Library/Fonts/Supplemental/GeezaPro.ttc",
        "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Bold.ttf",
    ],
    "bengali": [
        "/system/fonts/NotoSerifBengali-VF.ttf",
        "C:/Windows/Fonts/NirmalaB.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf",
    ],
    "gurmukhi": [
        "/system/fonts/NotoSerifGurmukhi-VF.ttf",
        "C:/Windows/Fonts/NirmalaB.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansGurmukhi-Regular.ttf",
    ],
    "tamil": [
        "/system/fonts/NotoSansTamil-VF.ttf",
        "C:/Windows/Fonts/NirmalaB.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf",
    ],
    "telugu": [
        "/system/fonts/NotoSansTelugu-VF.ttf",
        "C:/Windows/Fonts/NirmalaB.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansTelugu-Regular.ttf",
    ],
    "gujarati": [
        "/system/fonts/NotoSerifGujarati-VF.ttf",
        "C:/Windows/Fonts/NirmalaB.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansGujarati-Regular.ttf",
    ],
    "malayalam": [
        "/system/fonts/NotoSerifMalayalam-VF.ttf",
        "C:/Windows/Fonts/NirmalaB.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansMalayalam-Regular.ttf",
    ],
    "thai": [
        "/system/fonts/NotoSansThai-Bold.ttf",
        "C:/Windows/Fonts/leelawdb.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansThai-Bold.ttf",
    ],
    "georgian": [
        "/system/fonts/NotoSerifGeorgian-VF.ttf",
        "C:/Windows/Fonts/sylfaen.ttf",
        "/usr/share/fonts/truetype/noto/NotoSerifGeorgian-Regular.ttf",
    ],
    "armenian": [
        "/system/fonts/NotoSerifArmenian-VF.ttf",
        "C:/Windows/Fonts/sylfaen.ttf",
        "/usr/share/fonts/truetype/noto/NotoSerifArmenian-Regular.ttf",
    ],
}


def resolve_font_path(script: str) -> str | None:
    if script in _RESOLVED_PATHS:
        return _RESOLVED_PATHS[script]
    for path in CANDIDATES.get(script, []) + CANDIDATES["serif"]:
        if os.path.isfile(path):
            _RESOLVED_PATHS[script] = path
            return path
    return None


def get_font(script: str, size: int) -> ImageFont.FreeTypeFont:
    key = (script, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    path = resolve_font_path(script)
    if path:
        try:
            font = ImageFont.truetype(path, size)
            _FONT_CACHE[key] = font
            return font
        except Exception:
            pass
    fallback = resolve_font_path("serif")
    font = ImageFont.truetype(fallback, size) if fallback else ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font
