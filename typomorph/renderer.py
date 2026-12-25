"""Frame renderer, single-frame previewer, and FFmpeg mastering pipeline."""
import json
import math
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .audio import prepare_mastered_audio, resolve_audio_source
from .camera import affine_sample, build_timeline, sample_camera, smootherstep
from .config import H, MASTER_H, MASTER_W, W, get_cache_dir
from .face import build_auto_stops
from .fonts import get_font
from .mosaic import build_halftone_layers, build_or_load_masks, crop_to_9x16_face_aware


def render_frame(
    t: float,
    duration: float,
    segments,
    t_intro: float,
    t_pull_end: float,
    t_hold_end: float,
    im_uniform: Image.Image,
    im_portrait: Image.Image,
    im_mask_weave: Image.Image,
    lang_grid,
    vx: np.ndarray,
    vy: np.ndarray,
    cfg: Dict[str, Any],
    fonts,
) -> Image.Image:
    f_intro, f_hero, f_topcap, f_pill = fonts
    grid_y, grid_x = len(lang_grid), len(lang_grid[0])
    bg_rgb = tuple(int(c) for c in (cfg.get("bg_rgb") or [8, 5, 2]))

    cx, cy, zoom, roll, kind, seg_p, meta = sample_camera(segments, t)

    if t < t_intro:
        frame = Image.new("RGB", (W, H), bg_rgb)
        alpha_in = smootherstep(min(1.0, t / 0.42))
        fade_out = 1.0 - smootherstep(max(0.0, (t - (t_intro - 0.28)) / 0.28))
        a = alpha_in * fade_out
        if a > 0.02:
            glow_img = Image.new("RGB", (W, H), bg_rgb)
            gd = ImageDraw.Draw(glow_img)
            hb = gd.textbbox((0, 0), cfg["phrase"], font=f_hero)
            hx = (W - (hb[2] - hb[0])) // 2
            hy = (H - (hb[3] - hb[1])) // 2 - 20
            tr, tg, tb = cfg.get("tint_rgb") or [1.05, 0.96, 0.84]
            gd.text((hx, hy), cfg["phrase"], fill=(min(255, int(225 * tr * a)), min(255, int(175 * tg * a)), min(255, int(105 * tb * a))), font=f_hero)
            glow_img = glow_img.filter(ImageFilter.GaussianBlur(radius=24))

            f_arr = np.asarray(frame, dtype=np.float32) + np.asarray(glow_img, dtype=np.float32) * 0.90
            frame = Image.fromarray(np.clip(f_arr, 0, 255).astype(np.uint8), "RGB")
            vd = ImageDraw.Draw(frame)
            c_hero = tuple(int(bg_rgb[k] + (254 - bg_rgb[k]) * a) for k in range(3))
            vd.text((hx, hy), cfg["phrase"], fill=c_hero, font=f_hero)

            if cfg.get("captions", True):
                c_intro = tuple(int(bg_rgb[k] + (232 - bg_rgb[k]) * a) for k in range(3))
                for idx, line in enumerate((cfg.get("intro1", ""), cfg.get("intro2", ""))):
                    if not line:
                        continue
                    tb_box = vd.textbbox((0, 0), line, font=f_intro)
                    vd.text(((W - (tb_box[2] - tb_box[0])) // 2, 420 + idx * 78), line, fill=c_intro, font=f_intro)
        return frame

    morph = smootherstep((t - (t_intro + 0.65)) / max(0.8, (t_pull_end - t_intro - 0.65))) if t < t_pull_end else 1.0

    use_mblur = bool(cfg.get("motion_blur", True)) and kind in ("swoop", "finale_pullout")
    if use_mblur:
        dt_s = 0.022
        cx_p, cy_p, z_p, r_p, _, _, _ = sample_camera(segments, max(t_intro, t - dt_s))
        cx_n, cy_n, z_n, r_n, _, _, _ = sample_camera(segments, min(duration, t + dt_s))
        vel = math.hypot((cx_n - cx_p) * zoom, (cy_n - cy_p) * zoom) + abs(math.log(z_n / max(1e-4, z_p))) + abs(r_n - r_p) * 0.015
        if vel > 0.032:
            s1, _ = affine_sample(im_portrait, cx_p, cy_p, z_p, r_p)
            s2, crop_box = affine_sample(im_portrait, cx, cy, zoom, roll)
            s3, _ = affine_sample(im_portrait, cx_n, cy_n, z_n, r_n)
            blended_arr = (
                np.asarray(s1, dtype=np.float32) * 0.24
                + np.asarray(s2, dtype=np.float32) * 0.52
                + np.asarray(s3, dtype=np.float32) * 0.24
            )
            frame = Image.fromarray(np.clip(blended_arr, 0, 255).astype(np.uint8), "RGB")
        else:
            frame, crop_box = affine_sample(im_portrait, cx, cy, zoom, roll)
    else:
        if morph <= 0.002:
            frame, crop_box = affine_sample(im_uniform, cx, cy, zoom, roll)
        elif morph >= 0.998:
            frame, crop_box = affine_sample(im_portrait, cx, cy, zoom, roll)
        else:
            u_im, crop_box = affine_sample(im_uniform, cx, cy, zoom, roll)
            p_im, _ = affine_sample(im_portrait, cx, cy, zoom, roll)
            frame = Image.blend(u_im, p_im, morph)

    # Interactive glowing touch cursor & language pill during tour holds
    if kind == "tour_hold" and cfg.get("cursor", True):
        glow_fade = smootherstep(min(1.0, seg_p / 0.18)) * (1.0 - smootherstep(max(0.0, (seg_p - 0.82) / 0.18)))
        if glow_fade > 0.01:
            cur_x = W * (0.50 + 0.095 * math.sin(seg_p * math.pi * 1.5 - 0.6))
            cur_y = H * (0.49 + 0.045 * math.cos(seg_p * math.pi * 1.25))

            vp_arr = np.asarray(frame, dtype=np.float32)
            sub_m, _ = affine_sample(im_mask_weave, cx, cy, zoom, roll)
            vmask = np.asarray(sub_m, dtype=np.float32) / 255.0

            d2 = (vx - cur_x) ** 2 + (vy - cur_y) ** 2
            bloom = np.exp(-d2 / (2.0 * (165.0 ** 2))) * glow_fade
            text_glow = bloom * (vmask ** 0.8) * 1.45

            vp_arr[:, :, 0] = np.clip(vp_arr[:, :, 0] * (1.0 + 0.35 * bloom) + 115.0 * text_glow, 0, 255)
            vp_arr[:, :, 1] = np.clip(vp_arr[:, :, 1] * (1.0 + 0.28 * bloom) + 88.0 * text_glow, 0, 255)
            vp_arr[:, :, 2] = np.clip(vp_arr[:, :, 2] * (1.0 + 0.18 * bloom) + 48.0 * text_glow, 0, 255)
            frame = Image.fromarray(vp_arr.astype(np.uint8), "RGB")

            vd = ImageDraw.Draw(frame)
            r_out = 24
            vd.ellipse([cur_x - r_out, cur_y - r_out, cur_x + r_out, cur_y + r_out], outline=(255, 240, 210), width=3)
            vd.ellipse([cur_x - 5, cur_y - 5, cur_x + 5, cur_y + 5], fill=(255, 250, 236))

            if cfg.get("tooltip", True) and glow_fade > 0.25:
                x0c, y0c, crop_w, crop_h = crop_box
                mx = x0c + (cur_x / W) * crop_w
                my = y0c + (cur_y / H) * crop_h
                gx = min(grid_x - 1, max(0, int(mx / MASTER_W * grid_x)))
                gy = min(grid_y - 1, max(0, int(my / MASTER_H * grid_y)))
                lang_label = meta.get("label") or lang_grid[gy][gx]

                pb = vd.textbbox((0, 0), lang_label, font=f_pill)
                pw, ph = pb[2] - pb[0], pb[3] - pb[1]
                px0 = int(cur_x - pw / 2 - 22)
                py0 = int(cur_y - 78 - ph)
                px1 = int(cur_x + pw / 2 + 22)
                py1 = int(cur_y - 48)
                vd.rounded_rectangle([px0, py0, px1, py1], radius=18, fill=(14, 9, 5), outline=(165, 134, 92), width=2)
                vd.text((px0 + 22, py0 + 6), lang_label, fill=(248, 230, 198), font=f_pill)

    # Optional subtle parallax bokeh light motes
    if cfg.get("light_motes", False) and t >= t_intro:
        m_alpha = smootherstep(min(1.0, (t - t_intro) / 1.5))
        if m_alpha > 0.02:
            overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            od = ImageDraw.Draw(overlay)
            tr, tg, tb = cfg.get("tint_rgb") or [1.05, 0.95, 0.84]
            mr, mg, mb = min(255, int(248 * tr)), min(255, int(230 * tg)), min(255, int(205 * tb))
            for k in range(22):
                seed_x = ((k * 197 + 43) % 1000) / 1000.0
                seed_y = ((k * 313 + 71) % 1000) / 1000.0
                spd = 0.012 + (k % 5) * 0.004
                rad = 2 + (k % 4)
                mx_p = ((seed_x + 0.025 * math.sin(t * 0.45 + k) - (cx - 0.5) * 0.15) % 1.0) * W
                my_p = ((seed_y - t * spd - (cy - 0.5) * 0.15) % 1.0) * H
                twinkle = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * (1.1 + (k % 3) * 0.4) + k * 1.7))
                al = int(42 * m_alpha * twinkle)
                if al > 3:
                    od.ellipse([mx_p - rad * 2.2, my_p - rad * 2.2, mx_p + rad * 2.2, my_p + rad * 2.2], fill=(mr, mg, mb, al // 3))
                    od.ellipse([mx_p - rad, my_p - rad, mx_p + rad, my_p + rad], fill=(mr, mg, mb, al))
            frame = Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")

    # Minimal floating poetic captions
    if cfg.get("captions", True):
        vd = ImageDraw.Draw(frame)
        top_txt, top_alpha = None, 0.0
        c1_s, c1_e = t_intro + 0.55, t_pull_end - 0.35
        c2_s, c2_e = t_pull_end + 0.20, t_hold_end + 0.25
        if c1_s <= t <= c1_e and cfg.get("float_caption1"):
            top_txt = cfg["float_caption1"]
            top_alpha = smootherstep(min(1.0, (t - c1_s) / 0.55)) * smootherstep(min(1.0, (c1_e - t) / 0.55))
        elif c2_s <= t <= c2_e and cfg.get("float_caption2"):
            top_txt = cfg["float_caption2"]
            top_alpha = smootherstep(min(1.0, (t - c2_s) / 0.55)) * smootherstep(min(1.0, (c2_e - t) / 0.55))

        if top_txt and top_alpha > 0.02:
            tb_box = vd.textbbox((0, 0), top_txt, font=f_topcap)
            tw = tb_box[2] - tb_box[0]
            tx, ty = (W - tw) // 2, 170
            c_top = tuple(int(18 + 232 * top_alpha) for _ in range(3))
            vd.text((tx + 2, ty + 2), top_txt, fill=(6, 4, 2), font=f_topcap)
            vd.text((tx, ty), top_txt, fill=c_top, font=f_topcap)

    return frame


def render_video(cfg: Dict[str, Any], preview_time: Optional[float] = None, preview_out: Optional[str] = None) -> Dict[str, Any]:
    t0 = time.time()
    photo_path = cfg.get("photo")
    if not photo_path or not os.path.isfile(photo_path):
        raise FileNotFoundError(f"Photo not found: {photo_path}")

    mask_burst, mask_weave, lang_grid = build_or_load_masks(cfg["phrase"])
    im_9x16, face = crop_to_9x16_face_aware(photo_path, cfg)
    im_uniform, im_portrait, im_mask_weave = build_halftone_layers(im_9x16, face, mask_burst, mask_weave, cfg)

    duration = float(cfg["duration"])
    fps = int(cfg["fps"])
    stops = cfg.get("stops") or build_auto_stops(face, duration, cfg)
    segments, t_intro, t_pull_end, t_hold_end = build_timeline(duration, stops, cfg)

    vy, vx = np.mgrid[0:H, 0:W].astype(np.float32)
    fonts = (
        get_font("serif_italic", 58),
        get_font("serif_bold", 104),
        get_font("serif_italic", 46),
        get_font("serif_italic", 28),
    )

    if preview_time is not None:
        pt = max(0.0, min(duration, float(preview_time)))
        fr = render_frame(
            pt, duration, segments, t_intro, t_pull_end, t_hold_end,
            im_uniform, im_portrait, im_mask_weave, lang_grid, vx, vy, cfg, fonts,
        )
        pout = Path(preview_out) if preview_out else (get_cache_dir() / f"preview_{pt:.1f}s.jpg")
        pout.parent.mkdir(parents=True, exist_ok=True)
        fr.save(pout, "JPEG", quality=93)
        return {
            "mode": "preview",
            "output": str(pout),
            "timestamp": pt,
            "face": face,
            "stops": stops,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    out_str = cfg.get("output")
    if not out_str:
        stem = Path(photo_path).stem[:24]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_str = str(Path.cwd() / f"typomorph_{stem}_{ts}.mp4")
    out_path = Path(out_str).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    audio_src = resolve_audio_source(cfg.get("audio"))
    tmp_audio = prepare_mastered_audio(audio_src, duration, cfg) if audio_src else None

    total_frames = int(round(duration * fps))
    print(f"[*] Face backend: {face['backend']} (conf={face['confidence']}, roll={face['roll_deg']}°)", flush=True)
    print(f"[*] Rendering {total_frames} frames ({W}x{H} @ {fps}fps, {duration:.1f}s, preset={cfg['preset']})...", flush=True)

    ff_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
    ]
    if tmp_audio and tmp_audio.is_file():
        ff_cmd += ["-i", str(tmp_audio), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-shortest"]
    ff_cmd += [
        "-vf", "unsharp=3:3:0.35:3:3:0.0",
        "-c:v", "libx264", "-profile:v", "high", "-level", "4.2",
        "-preset", "fast", "-crf", str(int(cfg.get("crf", 18))),
        "-maxrate", str(cfg.get("maxrate", "14M")), "-bufsize", "28M",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    step_log = max(45, total_frames // 6)
    for fi in range(total_frames):
        t = fi / fps
        fr = render_frame(
            t, duration, segments, t_intro, t_pull_end, t_hold_end,
            im_uniform, im_portrait, im_mask_weave, lang_grid, vx, vy, cfg, fonts,
        )
        proc.stdin.write(fr.tobytes())
        if (fi + 1) % step_log == 0 or fi == total_frames - 1:
            print(f"    progress: {fi + 1}/{total_frames} ({int((fi + 1) * 100 / total_frames)}%)", flush=True)

    proc.stdin.close()
    ret = proc.wait()
    if tmp_audio and tmp_audio.exists():
        try:
            tmp_audio.unlink()
        except OSError:
            pass
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with code {ret}")

    sidecar = get_cache_dir() / "last_render.json"
    report = {
        "mode": "render",
        "output": str(out_path),
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "duration": duration,
        "fps": fps,
        "preset": cfg["preset"],
        "audio_source": str(audio_src) if audio_src else None,
        "face": face,
        "stops": stops,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sidecar.write_text(json.dumps({**cfg, **{"stops": stops, "last_report": report}}, indent=2), encoding="utf-8")
    print(f"[+] Done in {report['elapsed_sec']}s -> {out_path} ({report['size_mb']} MB)", flush=True)
    return report
