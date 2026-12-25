"""Sub-pixel 2D affine camera engine with smooth rotation, logarithmic zoom, and shutter motion blur."""
import math
from typing import Any, Dict, List, Tuple

from PIL import Image

from .config import H, W


def smootherstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def ease_out_expo(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 if x >= 1.0 else 1.0 - pow(2.0, -9.0 * x)


def log_lerp(a: float, b: float, p: float) -> float:
    return math.exp(math.log(max(1e-4, a)) * (1.0 - p) + math.log(max(1e-4, b)) * p)


def build_timeline(
    duration: float,
    stops: List[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Tuple[List[Tuple[float, float, str, Tuple[float, float, float, float], Tuple[float, float, float, float], Dict[str, Any]]], float, float, float]:
    """
    Constructs a multi-act timeline where every pose is (cx, cy, zoom, roll_deg).
    Scales seamlessly from 5s to 30s.
    """
    dur = max(5.0, min(30.0, float(duration)))
    z_burst = float(cfg.get("zoom_burst", 5.8))
    use_roll = bool(cfg.get("camera_roll", True))
    max_roll = float(cfg.get("max_roll_deg", 3.2)) if use_roll else 0.0

    t_intro = min(1.25, dur * 0.065)
    t_pull_end = min(5.6, max(2.8, dur * 0.21))
    t_hold_end = min(8.2, max(3.8, t_pull_end + min(2.6, dur * 0.095)))

    end_pull_dur = min(3.8, max(2.2, dur * 0.13)) if (cfg.get("end_pullback", True) and dur >= 12.0) else 0.0
    tour_total = max(1.2, dur - t_hold_end - end_pull_dur)
    total_w = sum(float(s.get("weight", 1.0)) for s in stops) or 1.0

    burst_roll = -max_roll * 0.85 if use_roll else 0.0
    segments = [
        (0.0, t_intro, "intro", (0.5, 0.5, z_burst, burst_roll), (0.5, 0.5, z_burst, burst_roll), {}),
        (t_intro, t_pull_end, "pullout", (0.5, 0.5, z_burst, burst_roll), (0.5, 0.5, 1.0, 0.0), {}),
        (t_pull_end, t_hold_end, "reveal_hold", (0.5, 0.5, 1.0, 0.0), (0.5, 0.48, 1.08, 0.0), {}),
    ]

    cur_t = t_hold_end
    cur_pose = (0.5, 0.48, 1.08, 0.0)
    for idx, st in enumerate(stops):
        slot = tour_total * (float(st.get("weight", 1.0)) / total_w)
        swoop_dur = min(1.35, slot * 0.30)

        sx = float(st["x"])
        sy = float(st["y"])
        sz = float(st.get("zoom", 3.2))
        sr = float(st.get("roll", 0.0)) if use_roll else 0.0

        ex = float(st.get("to_x", sx))
        ey = float(st.get("to_y", sy))
        ez = float(st.get("to_zoom", sz * 1.05))
        er = float(st.get("to_roll", sr)) if use_roll else 0.0

        t_sw_end = cur_t + swoop_dur
        t_st_end = cur_t + slot

        segments.append((cur_t, t_sw_end, "swoop", cur_pose, (sx, sy, sz, sr), {"stop_idx": idx}))
        segments.append((t_sw_end, t_st_end, "tour_hold", (sx, sy, sz, sr), (ex, ey, ez, er), {"stop_idx": idx, "label": st.get("label")}))
        cur_t = t_st_end
        cur_pose = (ex, ey, ez, er)

    if end_pull_dur > 0.1:
        segments.append((cur_t, dur, "finale_pullout", cur_pose, (0.5, 0.5, 1.0, 0.0), {}))

    return segments, t_intro, t_pull_end, t_hold_end


def sample_camera(segments, t: float):
    for s0, s1, kind, p0, p1, meta in segments:
        if t <= s1 or s1 >= segments[-1][1]:
            p = 0.0 if s1 <= s0 else max(0.0, min(1.0, (t - s0) / (s1 - s0)))
            if kind == "pullout":
                ep = ease_out_expo(p) * 0.55 + smootherstep(p) * 0.45
            elif kind in ("swoop", "finale_pullout"):
                ep = smootherstep(p)
            elif kind == "tour_hold":
                ep = 0.35 * p + 0.65 * smootherstep(p)
            else:
                ep = p
            cx = p0[0] + (p1[0] - p0[0]) * ep
            cy = p0[1] + (p1[1] - p0[1]) * ep
            zoom = log_lerp(p0[2], p1[2], ep)
            roll = p0[3] + (p1[3] - p0[3]) * ep
            return cx, cy, zoom, roll, kind, p, meta
    last = segments[-1]
    return last[4][0], last[4][1], last[4][2], last[4][3], last[2], 1.0, last[5]


def affine_sample(pil_img: Image.Image, cx_norm: float, cy_norm: float, zoom: float, roll_deg: float = 0.0, out_w: int = W, out_h: int = H):
    """
    Single-pass sub-pixel 2D similarity transform (scale + rotation + translation).
    Automatically pads zoom slightly when rotated so corners never expose black edges.
    """
    mw, mh = pil_img.size
    rad = math.radians(roll_deg)
    ca_abs, sa_abs = abs(math.cos(rad)), abs(math.sin(rad))

    # Ensure rotated viewport stays cleanly inside master bounds
    eff_zoom = max(zoom, 1.0)
    if abs(roll_deg) > 0.05:
        need_scale = max(ca_abs + sa_abs * (out_h / out_w), ca_abs + sa_abs * (out_w / out_h))
        eff_zoom = max(eff_zoom, need_scale)

    crop_w = mw / eff_zoom
    crop_h = mh / eff_zoom
    # Clamp center so the rotated bounding box remains inside master canvas
    half_bw = 0.5 * (crop_w * ca_abs + crop_h * sa_abs)
    half_bh = 0.5 * (crop_w * sa_abs + crop_h * ca_abs)
    cx_px = max(half_bw, min(mw - half_bw, cx_norm * mw))
    cy_px = max(half_bh, min(mh - half_bh, cy_norm * mh))

    s = crop_w / out_w
    ca = math.cos(rad) * s
    sa = math.sin(rad) * s
    tx = cx_px - ca * (out_w * 0.5) - sa * (out_h * 0.5)
    ty = cy_px + sa * (out_w * 0.5) - ca * (out_h * 0.5)

    out = pil_img.transform(
        (out_w, out_h),
        Image.Transform.AFFINE,
        (ca, sa, tx, -sa, ca, ty),
        resample=Image.Resampling.BICUBIC,
    )
    return out, (cx_px - crop_w * 0.5, cy_px - crop_h * 0.5, crop_w, crop_h)
