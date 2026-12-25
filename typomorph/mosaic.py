import gc
"""Dual-weave 60-language halftone typography mask generator and optical halation compositor."""
import hashlib
import json
import random
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

from .config import MASTER_H, MASTER_W, get_cache_dir
from .face import detect_face
from .fonts import get_font

LANGUAGES_60: List[Tuple[str, str, str]] = [
    ("English", "I love you", "latin"),
    ("Hindi", "मुझे तुमसे प्यार है", "devanagari"),
    ("Italian", "Ti amo", "latin"),
    ("French", "Je t'aime", "latin"),
    ("Spanish", "Te amo", "latin"),
    ("German", "Ich liebe dich", "latin"),
    ("Portuguese", "Eu te amo", "latin"),
    ("Polish", "Kocham cię", "latin"),
    ("Turkish", "Seni seviyorum", "latin"),
    ("Dutch", "Ik hou van jou", "latin"),
    ("Czech", "Miluji tě", "latin"),
    ("Finnish", "Rakastan sinua", "latin"),
    ("Swedish", "Jag älskar dig", "latin"),
    ("Norwegian", "Jeg elsker deg", "latin"),
    ("Indonesian", "Aku cinta kamu", "latin"),
    ("Albanian", "Të dua", "latin"),
    ("Slovak", "Ľúbim ťa", "latin"),
    ("Latvian", "Es tevi mīlu", "latin"),
    ("Lithuanian", "Aš tave myliu", "latin"),
    ("Korean", "사랑해", "cjk"),
    ("Japanese", "愛してる", "cjk"),
    ("Chinese", "我爱你", "cjk"),
    ("Russian", "Я тебя люблю", "latin"),
    ("Greek", "Σ' αγαπώ", "latin"),
    ("Arabic", "أحبك", "arabic"),
    ("Persian", "دوستت دارم", "arabic"),
    ("Nepali", "म तिमीलाई माया गर्छु", "devanagari"),
    ("Marathi", "माझं तुझ्यावर प्रेम आहे", "devanagari"),
    ("Bengali", "আমি তোমায় ভালোবাসি", "bengali"),
    ("Punjabi", "ਮੈਂ ਤੈਨੂੰ ਪਿਆਰ ਕਰਦਾ ਹਾਂ", "gurmukhi"),
    ("Tamil", "நான் உன்னை காதலிக்கிறேன்", "tamil"),
    ("Telugu", "నేను నిన్ను ప్రేమిస్తున్నాను", "telugu"),
    ("Gujarati", "હું તને પ્રેમ કરું છું", "gujarati"),
    ("Malayalam", "ഞാൻ നിന്നെ സ്നേഹിക്കുന്നു", "malayalam"),
    ("Vietnamese", "Anh yêu em", "latin"),
    ("Thai", "ฉันรักคุณ", "thai"),
    ("Swahili", "Nakupenda", "latin"),
    ("Irish", "Is breá liom tú", "latin"),
    ("Afrikaans", "Ek is lief vir jou", "latin"),
    ("Hawaiian", "Aloha au iā ʻoe", "latin"),
    ("Tagalog", "Mahal kita", "latin"),
    ("Romanian", "Te iubesc", "latin"),
    ("Hungarian", "Szeretlek", "latin"),
    ("Croatian", "Volim te", "latin"),
    ("Ukrainian", "Я тебе кохаю", "latin"),
    ("Catalan", "T'estimo", "latin"),
    ("Danish", "Jeg elsker dig", "latin"),
    ("Icelandic", "Ég elska þig", "latin"),
    ("Welsh", "Rwy'n dy garu di", "latin"),
    ("Estonian", "Ma armastan sind", "latin"),
    ("Esperanto", "Mi amas vin", "latin"),
    ("Latin", "Te amo", "latin"),
    ("Malay", "Saya cinta padamu", "latin"),
    ("Zulu", "Ngiyakuthanda", "latin"),
    ("Hausa", "Ina son ki", "latin"),
    ("Somali", "Waan ku jeclahay", "latin"),
    ("Bulgarian", "Обичам те", "latin"),
    ("Serbian", "Волим те", "latin"),
    ("Georgian", "მიყვარხარ", "georgian"),
    ("Armenian", "Ես քեզ սիրում եմ", "armenian"),
]


def build_or_load_masks(center_phrase: str = "I love you") -> Tuple[np.ndarray, np.ndarray, List[List[str]]]:
    """
    Pre-renders and caches TWO 2160x3840 (9:16 2x supersampled) typographic masks:
      1. mask_burst: Opening explosion with glowing hero center_phrase.
      2. mask_weave: Ultra-dense dual-pass halftone weave (~300 primary rows + offset depth weave)
         so letters form a crisp portrait on pure dark background with zero flat photo bleed.
    """
    cache_dir = get_cache_dir()
    sig = hashlib.md5(f"tm_v1|{MASTER_W}x{MASTER_H}|{center_phrase}".encode("utf-8")).hexdigest()[:10]
    burst_path = cache_dir / f"burst_{sig}.png"
    weave_path = cache_dir / f"weave_{sig}.png"
    grid_path = cache_dir / f"grid_{sig}.json"

    if burst_path.is_file() and weave_path.is_file() and grid_path.is_file():
        mb = np.asarray(Image.open(burst_path).convert("L"), dtype=np.float32) / 255.0
        mw = np.asarray(Image.open(weave_path).convert("L"), dtype=np.float32) / 255.0
        grid = json.loads(grid_path.read_text(encoding="utf-8"))
        return mb, mw, grid

    print("[*] Building 2160x3840 60-language dual-weave masks (cached once)...", flush=True)

    # 1. Burst mask
    c_burst = Image.new("L", (MASTER_W, MASTER_H), 0)
    d_burst = ImageDraw.Draw(c_burst)
    rng1 = random.Random(20261224)

    hero_font = get_font("serif_bold", 82)
    hb = d_burst.textbbox((0, 0), center_phrase, font=hero_font)
    hw, hh = hb[2] - hb[0], hb[3] - hb[1]
    hx0 = (MASTER_W - hw) // 2
    hy0 = (MASTER_H - hh) // 2
    hero_rect = (hx0 - 26, hy0 - 18, hx0 + hw + 26, hy0 + hh + 18)

    y = 4
    while y < MASTER_H - 8:
        row_h = rng1.choice([24, 26, 28, 30])
        x = -rng1.randint(0, 42)
        while x < MASTER_W:
            _, phrase, script = rng1.choice(LANGUAGES_60)
            fsize = max(18, min(30, row_h + rng1.randint(-3, 2)))
            if script in ("cjk", "devanagari", "bengali", "tamil", "telugu", "malayalam", "gujarati", "gurmukhi"):
                fsize = max(17, int(fsize * 0.88))
            font = get_font(script, fsize)
            try:
                tb = d_burst.textbbox((0, 0), phrase, font=font)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
            except Exception:
                font = get_font("latin", fsize)
                phrase = "I love you"
                tb = d_burst.textbbox((0, 0), phrase, font=font)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]

            wx0, wy0, wx1, wy1 = x, y, x + tw, y + row_h
            if not (wx1 < hero_rect[0] or wx0 > hero_rect[2] or wy1 < hero_rect[1] or wy0 > hero_rect[3]):
                x += max(24, tw + 10)
                continue

            y_off = y + max(0, (row_h - th) // 2) - tb[1]
            try:
                d_burst.text((x, y_off), phrase, fill=rng1.randint(170, 255), font=font)
            except Exception:
                pass
            x += tw + rng1.randint(5, 11)
        y += row_h - 2
    d_burst.text((hx0 - hb[0], hy0 - hb[1]), center_phrase, fill=255, font=hero_font)

    # 2. Dual-pass halftone weave (~300 primary rows + offset depth weave)
    c_p1 = Image.new("L", (MASTER_W, MASTER_H), 0)
    d_p1 = ImageDraw.Draw(c_p1)
    rng2 = random.Random(20261227)
    grid_x, grid_y = 24, 42
    lang_grid = [["English"] * grid_x for _ in range(grid_y)]

    y = 0
    while y < MASTER_H - 2:
        row_h = rng2.choice([12, 13, 14])
        x = -rng2.randint(0, 34)
        while x < MASTER_W:
            lang_name, phrase, script = rng2.choice(LANGUAGES_60)
            fsize = max(12, min(15, row_h + rng2.randint(0, 1)))
            if script in ("cjk", "devanagari", "bengali", "tamil", "telugu", "malayalam", "gujarati", "gurmukhi"):
                fsize = max(11, int(fsize * 0.90))
            font = get_font(script, fsize)
            try:
                tb = d_p1.textbbox((0, 0), phrase, font=font)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
            except Exception:
                font = get_font("latin", fsize)
                phrase = "I love you"
                lang_name = "English"
                tb = d_p1.textbbox((0, 0), phrase, font=font)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]

            y_off = y + max(0, (row_h - th) // 2) - tb[1]
            try:
                d_p1.text((x, y_off), phrase, fill=rng2.randint(205, 255), font=font)
            except Exception:
                pass

            gx = min(grid_x - 1, max(0, int((x + tw * 0.5) / MASTER_W * grid_x)))
            gy = min(grid_y - 1, max(0, int((y + row_h * 0.5) / MASTER_H * grid_y)))
            lang_grid[gy][gx] = lang_name
            x += tw + rng2.randint(1, 4)
        y += row_h - 1

    c_p2 = Image.new("L", (MASTER_W, MASTER_H), 0)
    d_p2 = ImageDraw.Draw(c_p2)
    rng3 = random.Random(20261228)
    y = 6
    while y < MASTER_H - 2:
        row_h = rng3.choice([12, 13, 14])
        x = -rng3.randint(10, 50)
        while x < MASTER_W:
            _, phrase, script = rng3.choice(LANGUAGES_60)
            fsize = max(11, min(14, row_h))
            if script in ("cjk", "devanagari", "bengali", "tamil", "telugu", "malayalam", "gujarati", "gurmukhi"):
                fsize = max(11, int(fsize * 0.90))
            font = get_font(script, fsize)
            try:
                tb = d_p2.textbbox((0, 0), phrase, font=font)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
            except Exception:
                font = get_font("latin", fsize)
                phrase = "I love you"
                tb = d_p2.textbbox((0, 0), phrase, font=font)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]

            y_off = y + max(0, (row_h - th) // 2) - tb[1]
            try:
                d_p2.text((x, y_off), phrase, fill=rng3.randint(115, 165), font=font)
            except Exception:
                pass
            x += tw + rng3.randint(2, 5)
        y += row_h - 1

    arr1 = np.asarray(c_p1, dtype=np.uint8)
    arr2 = np.asarray(c_p2, dtype=np.uint8)
    combined = np.maximum(arr1, (arr2.astype(np.float32) * 0.56).astype(np.uint8))

    c_burst.save(burst_path, "PNG", optimize=True)
    Image.fromarray(combined, "L").save(weave_path, "PNG", optimize=True)
    grid_path.write_text(json.dumps(lang_grid), encoding="utf-8")

    return (
        np.asarray(c_burst, dtype=np.float32) / 255.0,
        combined.astype(np.float32) / 255.0,
        lang_grid,
    )


def crop_to_9x16_face_aware(photo_path: str, cfg: Dict[str, Any]) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    Loads photo, fixes EXIF, crops cleanly to 9:16 centered on the detected face (if wider/taller),
    resizes to 2160x3840, and runs facial landmark detection on the final 9:16 composition.
    """
    im = ImageOps.exif_transpose(Image.open(photo_path)).convert("RGB")
    w, h = im.size
    target_ar = MASTER_W / MASTER_H
    src_ar = w / h

    if abs(src_ar - target_ar) > 0.02:
        # Run face detection before cropping so horizontal/vertical crop centers on the subject!
        pre_face = detect_face(im) if cfg.get("auto_face", True) else None
        fcx = pre_face["center"]["x"] if pre_face else 0.50
        fcy = pre_face["center"]["y"] if pre_face else 0.36

        if src_ar > target_ar:
            new_w = int(round(h * target_ar))
            left = max(0, min(w - new_w, int(round(fcx * w - new_w * 0.5))))
            im = im.crop((left, 0, left + new_w, h))
        else:
            new_h = int(round(w / target_ar))
            bias = cfg.get("crop_y_bias")
            if bias is not None:
                top = max(0, min(h - new_h, int(round((h - new_h) * float(bias)))))
            else:
                top = max(0, min(h - new_h, int(round(fcy * h - new_h * 0.38))))
            im = im.crop((0, top, w, top + new_h))

    im = im.resize((MASTER_W, MASTER_H), Image.Resampling.LANCZOS)
    face = detect_face(im)
    return im, face


def build_halftone_layers(
    im_9x16: Image.Image,
    face: Dict[str, Any],
    mask_burst: np.ndarray,
    mask_weave: np.ndarray,
    cfg: Dict[str, Any],
) -> Tuple[Image.Image, Image.Image, Image.Image]:
    """Builds the 2160x3840 uniform burst layer and pure typographic halftone portrait layer (low-RAM)."""
    graded = im_9x16.filter(ImageFilter.UnsharpMask(radius=2.6, percent=155, threshold=2))
    graded = ImageEnhance.Contrast(graded).enhance(float(cfg["contrast"]))
    graded = ImageEnhance.Color(graded).enhance(float(cfg["saturation"]))
    arr = np.asarray(graded, dtype=np.float32)
    del graded

    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    p2, p98 = np.percentile(lum, [2, 98.5])
    span = max(30.0, p98 - p2)
    np.clip((lum - p2) / span, 0.0, 1.0, out=lum)
    lum = 0.02 + 0.98 * (lum ** 0.86)

    tr, tg, tb = cfg.get("tint_rgb") or [1.05, 0.96, 0.84]
    w_amt = float(cfg["warmth"])
    if cfg.get("color_pop_warm", False):
        warmness = np.clip((arr[:, :, 0] - arr[:, :, 2]) / 70.0, 0.0, 1.0)
        eff_w = np.clip(w_amt * (1.0 - 0.65 * warmness), 0.12, 0.88)
        del warmness
    else:
        eff_w = w_amt

    # In-place channel grading to avoid allocating extra 100MB float32 buffers
    arr[:, :, 0] = np.clip(lum * 250.0 * tr, 0, 255) * eff_w + arr[:, :, 0] * (1.0 - eff_w)
    arr[:, :, 1] = np.clip(lum * 232.0 * tg, 0, 255) * eff_w + arr[:, :, 1] * (1.0 - eff_w)
    arr[:, :, 2] = np.clip(lum * 212.0 * tb, 0, 255) * eff_w + arr[:, :, 2] * (1.0 - eff_w)
    del lum, eff_w

    # Smooth elliptical vignette centered gently on detected face
    fx, fy = face["center"]["x"], face["center"]["y"]
    yy = ((np.arange(MASTER_H, dtype=np.float32) / MASTER_H - min(0.46, max(0.32, fy))) * 1.55) ** 2
    xx = ((np.arange(MASTER_W, dtype=np.float32) / MASTER_W - (0.5 * 0.45 + fx * 0.55)) * 1.95) ** 2
    dist = np.sqrt(yy[:, None] + xx[None, :])
    del yy, xx
    v_str = float(cfg["vignette_strength"])
    vig = np.clip(1.0 - v_str * (np.clip((dist - 0.44) / 0.72, 0.0, 1.0) ** 1.65), 0.05, 1.0)
    del dist
    arr *= vig[:, :, None]
    np.clip(arr, 0, 255, out=arr)

    bg_arr = np.array(cfg.get("bg_rgb") or [8, 5, 2], dtype=np.float32)[None, None, :]
    uniform_fg = np.clip(
        np.array([238.0 * tr / 1.04, 210.0 * tg / 0.96, 165.0 * tb / 0.85], dtype=np.float32)[None, None, :],
        0, 255,
    )
    im_uniform = Image.fromarray(
        np.clip(bg_arr + (uniform_fg - bg_arr) * mask_burst[:, :, None], 0, 255).astype(np.uint8),
        "RGB",
    )

    clarity = float(cfg["photo_clarity"])
    t_boost = float(cfg["text_boost"])
    hal_amt = float(cfg["halation"])
    hal_rad = float(cfg["halation_radius"])
    shimmer = float(cfg["ambient_shimmer"])
    warm_shim = np.array([24.0 * tr, 18.0 * tg, 12.0 * tb], dtype=np.float32)[None, None, :] * (shimmer / 0.10)

    # In-place halftone compositing
    arr -= bg_arr
    arr *= (clarity + t_boost * (mask_weave ** 0.85))[:, :, None]
    arr += bg_arr
    arr += warm_shim * (mask_weave * (0.18 + 0.82 * vig))[:, :, None]
    del vig
    raw_u8 = np.clip(arr, 0, 255).astype(np.uint8)

    if hal_amt > 0.01:
        glow_im = Image.fromarray(raw_u8, "RGB").filter(ImageFilter.GaussianBlur(radius=hal_rad))
        arr += np.asarray(glow_im, dtype=np.float32) * hal_amt
        del glow_im
        im_portrait = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    else:
        im_portrait = Image.fromarray(raw_u8, "RGB")

    del arr, raw_u8
    im_mask = Image.fromarray((mask_weave * 255.0).astype(np.uint8), "L")
    gc.collect()
    return im_uniform, im_portrait, im_mask
