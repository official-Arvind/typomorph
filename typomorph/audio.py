"""Audio resolution (YouTube / YouTube Music via yt-dlp + local files) and spectral chorus hook slicer."""
import hashlib
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .config import get_cache_dir


def is_url(value: str) -> bool:
    v = value.strip().lower()
    return v.startswith(("http://", "https://", "ytsearch:", "ytsearch1:"))


def download_youtube_audio(url: str) -> Path:
    """Downloads highest-quality audio from any YouTube or YouTube Music URL via yt-dlp (cached)."""
    cache = get_cache_dir() / "audio"
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(url.strip().encode("utf-8")).hexdigest()[:14]

    # Return cached download if present
    for existing in cache.glob(f"yt_{key}.*"):
        if existing.stat().st_size > 10_000:
            return existing

    out_tpl = str(cache / f"yt_{key}.%(ext)s")
    print(f"[*] Fetching audio from YouTube / YT Music via yt-dlp...", flush=True)

    # Prefer python -m yt_dlp so it works identically on Windows CMD and Termux without PATH issues
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "--no-playlist",
        "-f", "bestaudio/best",
        "-o", out_tpl,
        "--no-warnings",
        "--quiet",
        url.strip(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        yt_bin = shutil.which("yt-dlp")
        if yt_bin:
            cmd[0:3] = [yt_bin]
            res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"yt-dlp failed for '{url}': {res.stderr.strip() or res.stdout.strip()}")

    matches = [p for p in cache.glob(f"yt_{key}.*") if p.stat().st_size > 10_000]
    if not matches:
        raise RuntimeError(f"yt-dlp completed but no audio file was found for '{url}'")
    return matches[0]


def resolve_audio_source(audio_spec: Optional[str]) -> Optional[Path]:
    if not audio_spec or str(audio_spec).strip().lower() in ("none", "off", "false"):
        return None
    spec = str(audio_spec).strip()
    if is_url(spec):
        return download_youtube_audio(spec)
    p = Path(spec).expanduser()
    if p.is_file():
        return p
    raise FileNotFoundError(f"Audio source not found: {audio_spec}")


def get_media_duration(path: Path) -> float:
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(path),
            ],
            text=True,
        ).strip()
        return float(out)
    except Exception:
        return 0.0


def find_best_chorus_start(audio_path: Path, clip_dur: float) -> float:
    """
    Finds the highest-impact vocal/chorus window of length `clip_dur` in any song.
    Combines overall RMS energy + vocal-band FFT spectral energy (300Hz-3500Hz)
    while ignoring slow intros (<15%) and fade-out outros (>82%).
    """
    total_dur = get_media_duration(audio_path)
    if total_dur <= clip_dur + 3.0:
        return 0.0

    try:
        sr = 8000
        raw = subprocess.check_output(
            ["ffmpeg", "-v", "quiet", "-i", str(audio_path), "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
        )
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        hop = sr // 2  # 0.5s frame resolution
        n_hops = len(samples) // hop
        win_hops = int(round(clip_dur * 2))
        if n_hops < win_hops + 4:
            return round(max(0.0, total_dur * 0.20), 2)

        frames = samples[: n_hops * hop].reshape(n_hops, hop)
        # 1. RMS loudness per 0.5s block
        rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-8)

        # 2. Vocal-band spectral energy (300Hz - 3500Hz) via rFFT
        spec = np.abs(np.fft.rfft(frames * np.hanning(hop)[None, :], axis=1))
        freqs = np.fft.rfftfreq(hop, d=1.0 / sr)
        vocal_mask = (freqs >= 300.0) & (freqs <= 3500.0)
        vocal_e = np.mean(spec[:, vocal_mask], axis=1)

        # Normalize & combine (60% vocal presence + 40% total energy)
        rms_n = rms / (np.percentile(rms, 95) + 1e-6)
        voc_n = vocal_e / (np.percentile(vocal_e, 95) + 1e-6)
        score = 0.40 * rms_n + 0.60 * voc_n

        # Sliding window mean across clip_dur
        kernel = np.ones(win_hops, dtype=np.float32) / win_hops
        smooth = np.convolve(score, kernel, mode="valid")

        lo = int(len(smooth) * 0.15)
        hi = max(lo + 1, int(len(smooth) * 0.82))
        best_idx = lo + int(np.argmax(smooth[lo:hi]))
        return round(best_idx * 0.5, 2)
    except Exception:
        return round(total_dur * 0.25, 2)


def prepare_mastered_audio(audio_path: Path, duration: float, cfg: Dict[str, Any]) -> Path:
    """
    Slices/loops and masters audio to 44.1kHz stereo AAC 256k for the exact reel duration.
    - Short clips (< duration) are seamlessly looped with FFmpeg equal-power `acrossfade`.
    - Full songs auto-detect the best vocal chorus hook (unless `audio_start` is specified)
      and apply EBU R128 `loudnorm` + smooth fades.
    """
    cache = get_cache_dir()
    tmp_audio = cache / f"master_audio_{os.getpid()}.m4a"
    src_dur = get_media_duration(audio_path)
    fade_in = float(cfg.get("audio_fade_in", 0.25))
    fade_out = float(cfg.get("audio_fade_out", 1.4))
    fo_start = max(0.5, duration - fade_out)

    if src_dur > 0 and src_dur < duration + 0.15:
        cf = min(2.2, src_dur * 0.18)
        eff_step = max(2.0, src_dur - cf)
        reps = max(2, int(math.ceil((duration + cf) / eff_step)))
        print(f"[*] Audio seamless acrossfade loop ({src_dur:.1f}s x{reps} -> {duration:.1f}s)...", flush=True)
        parts = [f"[0:a]atrim=0:{src_dur:.2f},asetpts=PTS-STARTPTS[a{i}]" for i in range(reps)]
        prev = "[a0]"
        for i in range(1, reps):
            nxt = f"[m{i}]"
            parts.append(f"{prev}[a{i}]acrossfade=d={cf:.2f}:c1=tri:c2=tri{nxt}")
            prev = nxt
        parts.append(f"{prev}atrim=0:{duration + 0.1:.2f},afade=t=out:st={fo_start:.2f}:d={fade_out:.2f}[aout]")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(audio_path),
                "-filter_complex", ";".join(parts), "-map", "[aout]",
                "-c:a", "aac", "-b:a", "256k", "-ar", "44100", "-ac", "2",
                str(tmp_audio),
            ],
            check=True,
        )
        return tmp_audio

    is_short_exact = src_dur > 0 and src_dur <= (duration + 3.0)
    start_sec = cfg.get("audio_start")
    if start_sec is None:
        start_sec = 0.0 if is_short_exact else find_best_chorus_start(audio_path, duration + 0.3)

    print(f"[*] Audio hook start: {start_sec:.1f}s (source: {src_dur:.1f}s)", flush=True)
    if is_short_exact:
        af = f"afade=t=out:st={fo_start:.2f}:d={min(0.8, fade_out):.2f}"
    else:
        af = (
            f"afade=t=in:st=0:d={max(0.35, fade_in):.2f},"
            f"afade=t=out:st={fo_start:.2f}:d={fade_out:.2f},"
            f"loudnorm=I=-14:TP=-1.5:LRA=11"
        )
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-ss", str(start_sec), "-i", str(audio_path),
            "-t", f"{duration + 0.15:.2f}",
            "-af", af,
            "-c:a", "aac", "-b:a", "256k", "-ar", "44100", "-ac", "2",
            str(tmp_audio),
        ],
        check=True,
    )
    return tmp_audio
