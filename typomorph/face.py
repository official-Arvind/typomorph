"""Real facial landmark detection (OpenCV YuNet ONNX) and automatic camera choreography."""
import math
import os
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from .config import get_cache_dir

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"


def ensure_yunet_model() -> Optional[Path]:
    """Locates or downloads the official 230 KB OpenCV YuNet ONNX face & 5-landmark model."""
    # Check local repo models/ folder first, then cache dir
    repo_model = Path(__file__).resolve().parent.parent / "models" / YUNET_FILENAME
    if repo_model.is_file() and repo_model.stat().st_size > 100_000:
        return repo_model

    cache_model = get_cache_dir() / YUNET_FILENAME
    if cache_model.is_file() and cache_model.stat().st_size > 100_000:
        return cache_model

    try:
        print(f"[*] Downloading YuNet face landmark model ({YUNET_FILENAME})...", flush=True)
        req = urllib.request.Request(YUNET_URL, headers={"User-Agent": "TypoMorph/1.0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = resp.read()
        target = repo_model if os.access(repo_model.parent, os.W_OK) else cache_model
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return target
    except Exception:
        return None


def _detect_yunet(pil_rgb: Image.Image) -> Optional[Dict[str, Any]]:
    try:
        import cv2
    except ImportError:
        return None
    if not hasattr(cv2, "FaceDetectorYN"):
        return None

    model_path = ensure_yunet_model()
    if not model_path:
        return None

    orig_w, orig_h = pil_rgb.size
    max_side = 960
    scale = min(1.0, max_side / max(orig_w, orig_h))
    dw, dh = max(64, int(round(orig_w * scale))), max(64, int(round(orig_h * scale)))
    small = pil_rgb.resize((dw, dh), Image.Resampling.BILINEAR)
    bgr = np.asarray(small, dtype=np.uint8)[:, :, ::-1].copy()

    detector = cv2.FaceDetectorYN.create(str(model_path), "", (dw, dh), score_threshold=0.55, nms_threshold=0.3, top_k=5)
    _, faces = detector.detect(bgr)
    if faces is None or len(faces) == 0:
        return None

    # Pick highest-confidence large primary face
    best = max(faces, key=lambda f: float(f[14]) * math.sqrt(max(1.0, float(f[2] * f[3]))))
    bx, by, bw, bh = float(best[0]) / dw, float(best[1]) / dh, float(best[2]) / dw, float(best[3]) / dh
    # YuNet 5 landmarks: right_eye(4,5), left_eye(6,7), nose(8,9), right_mouth(10,11), left_mouth(12,13)
    # Note: in image coords, right_eye is typically viewer's left, left_eye is viewer's right
    e1 = (float(best[4]) / dw, float(best[5]) / dh)
    e2 = (float(best[6]) / dw, float(best[7]) / dh)
    # Order viewer-left eye first, viewer-right eye second
    left_eye_v, right_eye_v = (e1, e2) if e1[0] <= e2[0] else (e2, e1)
    nose = (float(best[8]) / dw, float(best[9]) / dh)
    m1 = (float(best[10]) / dw, float(best[11]) / dh)
    m2 = (float(best[12]) / dw, float(best[13]) / dh)
    mouth_center = ((m1[0] + m2[0]) * 0.5, (m1[1] + m2[1]) * 0.5)

    # Compute natural head roll angle in degrees (positive = tilted right)
    dx_px = (right_eye_v[0] - left_eye_v[0]) * orig_w
    dy_px = (right_eye_v[1] - left_eye_v[1]) * orig_h
    roll_deg = math.degrees(math.atan2(dy_px, max(1.0, dx_px)))

    return {
        "backend": "yunet_onnx",
        "confidence": round(float(best[14]), 4),
        "box": {"x": round(bx, 4), "y": round(by, 4), "w": round(bw, 4), "h": round(bh, 4)},
        "center": {"x": round(bx + bw * 0.5, 4), "y": round(by + bh * 0.5, 4)},
        "left_eye": {"x": round(left_eye_v[0], 4), "y": round(left_eye_v[1], 4)},
        "right_eye": {"x": round(right_eye_v[0], 4), "y": round(right_eye_v[1], 4)},
        "nose": {"x": round(nose[0], 4), "y": round(nose[1], 4)},
        "mouth": {"x": round(mouth_center[0], 4), "y": round(mouth_center[1], 4)},
        "mouth_left": {"x": round(min(m1[0], m2[0]), 4), "y": round(m1[1] if m1[0] <= m2[0] else m2[1], 4)},
        "mouth_right": {"x": round(max(m1[0], m2[0]), 4), "y": round(m2[1] if m1[0] <= m2[0] else m1[1], 4)},
        "roll_deg": round(roll_deg, 2),
    }


def _detect_haar(pil_rgb: Image.Image) -> Optional[Dict[str, Any]]:
    try:
        import cv2
    except ImportError:
        return None
    cascade_path = getattr(cv2.data, "haarcascades", "") + "haarcascade_frontalface_default.xml"
    if not os.path.isfile(cascade_path):
        return None
    gray = np.asarray(pil_rgb.convert("L"), dtype=np.uint8)
    h, w = gray.shape
    clf = cv2.CascadeClassifier(cascade_path)
    rects = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(w // 8, w // 8))
    if len(rects) == 0:
        return None
    x, y, bw, bh = max(rects, key=lambda r: r[2] * r[3])
    fx, fy, fw, fh = x / w, y / h, bw / w, bh / h
    return {
        "backend": "opencv_haar",
        "confidence": 0.75,
        "box": {"x": round(fx, 4), "y": round(fy, 4), "w": round(fw, 4), "h": round(fh, 4)},
        "center": {"x": round(fx + fw * 0.5, 4), "y": round(fy + fh * 0.5, 4)},
        "left_eye": {"x": round(fx + fw * 0.32, 4), "y": round(fy + fh * 0.38, 4)},
        "right_eye": {"x": round(fx + fw * 0.68, 4), "y": round(fy + fh * 0.38, 4)},
        "nose": {"x": round(fx + fw * 0.50, 4), "y": round(fy + fh * 0.56, 4)},
        "mouth": {"x": round(fx + fw * 0.50, 4), "y": round(fy + fh * 0.74, 4)},
        "mouth_left": {"x": round(fx + fw * 0.35, 4), "y": round(fy + fh * 0.74, 4)},
        "mouth_right": {"x": round(fx + fw * 0.65, 4), "y": round(fy + fh * 0.74, 4)},
        "roll_deg": 0.0,
    }


def _detect_fallback(pil_rgb: Image.Image) -> Dict[str, Any]:
    small = np.asarray(pil_rgb.resize((90, 160)), dtype=np.float32).mean(axis=2)
    gy, gx = np.gradient(small)
    grad = np.hypot(gx, gy)
    band = grad[24:96, 18:76]
    thresh = np.percentile(band, 80)
    me = np.where(band >= thresh, band, 0.0)
    tot = float(me.sum()) + 1e-6
    by, bx = np.mgrid[24:96, 18:76]
    fy = max(0.26, min(0.54, float((by * me).sum() / tot) / 160.0))
    fx = max(0.34, min(0.68, float((bx * me).sum() / tot) / 90.0))
    fw, fh = 0.42, 0.28
    return {
        "backend": "gradient_fallback",
        "confidence": 0.40,
        "box": {"x": round(fx - fw * 0.5, 4), "y": round(fy - fh * 0.5, 4), "w": fw, "h": fh},
        "center": {"x": round(fx, 4), "y": round(fy, 4)},
        "left_eye": {"x": round(fx - 0.09, 4), "y": round(fy - 0.05, 4)},
        "right_eye": {"x": round(fx + 0.09, 4), "y": round(fy - 0.05, 4)},
        "nose": {"x": round(fx, 4), "y": round(fy + 0.01, 4)},
        "mouth": {"x": round(fx, 4), "y": round(fy + 0.075, 4)},
        "mouth_left": {"x": round(fx - 0.05, 4), "y": round(fy + 0.075, 4)},
        "mouth_right": {"x": round(fx + 0.05, 4), "y": round(fy + 0.075, 4)},
        "roll_deg": 0.0,
    }


def detect_face(pil_rgb: Image.Image) -> Dict[str, Any]:
    """Detects primary face & 5 landmarks using YuNet ONNX -> Haar -> Gradient fallback."""
    res = _detect_yunet(pil_rgb)
    if res is not None:
        return res
    res = _detect_haar(pil_rgb)
    if res is not None:
        return res
    return _detect_fallback(pil_rgb)


def build_auto_stops(face: Dict[str, Any], duration: float, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Auto-configures smooth multi-act camera choreography directly from detected facial landmarks,
    scaling zoom dynamically to face size and adding subtle head-roll-aware cinema camera rotation.
    """
    cx, cy = face["center"]["x"], face["center"]["y"]
    fw, fh = face["box"]["w"], face["box"]["h"]
    le = face["left_eye"]
    re = face["right_eye"]
    nose = face["nose"]
    mouth = face["mouth"]
    ml = face["mouth_left"]
    mr = face["mouth_right"]
    head_roll = float(face.get("roll_deg", 0.0))

    use_roll = bool(cfg.get("camera_roll", True))
    max_roll = float(cfg.get("max_roll_deg", 3.2)) if use_roll else 0.0
    # Subtle natural tilt aligned with the face (clamped so it feels cinematic, never seasick)
    r_eye_start = max(-max_roll, min(max_roll, head_roll * 0.35 - max_roll * 0.45)) if use_roll else 0.0
    r_eye_end = max(-max_roll, min(max_roll, head_roll * 0.35 + max_roll * 0.45)) if use_roll else 0.0
    r_smile_start = max(-max_roll, min(max_roll, -max_roll * 0.55)) if use_roll else 0.0
    r_smile_end = max(-max_roll, min(max_roll, max_roll * 0.35)) if use_roll else 0.0

    # Dynamic zoom scaling: closer faces need less zoom, farther faces need deeper zoom
    base_close = max(2.6, min(4.2, 1.35 / max(0.28, fw)))
    eye_zoom = round(min(4.0, base_close * 1.02), 2)
    smile_zoom = round(min(4.2, base_close * 1.12), 2)
    detail_zoom = round(max(2.2, base_close * 0.78), 2)
    med_zoom = round(max(1.55, min(2.15, 0.82 / max(0.32, fw))), 2)

    clamp = lambda v, lo=0.14, hi=0.86: round(max(lo, min(hi, v)), 4)

    # Act A: Silky horizontal eye-to-eye glide across bridge of nose
    stop_eyes = {
        "x": clamp(le["x"] - 0.015), "y": clamp(le["y"]), "zoom": eye_zoom, "roll": round(r_eye_start, 2),
        "to_x": clamp(re["x"] + 0.015), "to_y": clamp(re["y"]), "to_zoom": round(min(4.2, eye_zoom * 1.07), 2), "to_roll": round(r_eye_end, 2),
        "weight": 1.35, "label": None,
    }

    # Act B: Diagonal swoop to nose & smile/lips
    stop_smile = {
        "x": clamp(nose["x"] * 0.35 + mr["x"] * 0.65), "y": clamp(nose["y"] * 0.35 + mouth["y"] * 0.65), "zoom": smile_zoom, "roll": round(r_smile_start, 2),
        "to_x": clamp(ml["x"] * 0.65 + mouth["x"] * 0.35), "to_y": clamp(mouth["y"] + 0.015), "to_zoom": round(min(4.3, smile_zoom * 1.06), 2), "to_roll": round(r_smile_end, 2),
        "weight": 1.25, "label": "Persian",
    }

    # Act C: Portrait silhouette / cheek / hair / shoulders sweep
    side_dir = -1.0 if cx >= 0.50 else 1.0
    stop_silhouette = {
        "x": clamp(cx + side_dir * fw * 0.42), "y": clamp(cy + fh * 0.38), "zoom": detail_zoom, "roll": round(-r_eye_start * 0.6, 2),
        "to_x": clamp(cx - side_dir * fw * 0.18), "to_y": clamp(cy + fh * 0.75), "to_zoom": round(detail_zoom * 0.92, 2), "to_roll": round(r_eye_start * 0.4, 2),
        "weight": 1.10, "label": "French",
    }

    stops = [stop_eyes, stop_smile, stop_silhouette]

    # For longer 20-30s reels, add lower-detail sweep + radiant medium portrait arc before grand pull-out!
    if duration >= 20.0:
        stops.append({
            "x": clamp(cx - side_dir * fw * 0.30), "y": clamp(min(0.76, cy + fh * 1.05)), "zoom": round(max(2.0, detail_zoom * 0.85), 2), "roll": round(max_roll * 0.45, 2),
            "to_x": clamp(cx), "to_y": clamp(cy + fh * 0.25), "to_zoom": round(med_zoom * 1.15, 2), "to_roll": 0.0,
            "weight": 1.10, "label": None,
        })
    if duration >= 25.0:
        stops.append({
            "x": clamp(cx + 0.02), "y": clamp(cy), "zoom": med_zoom, "roll": round(-max_roll * 0.3, 2),
            "to_x": clamp(cx - 0.02), "to_y": clamp(cy + 0.02), "to_zoom": round(max(1.45, med_zoom * 0.88), 2), "to_roll": 0.0,
            "weight": 1.15, "label": None,
        })

    return stops
