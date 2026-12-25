#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail
pkg update -y
pkg install -y python python-numpy python-pillow ffmpeg x11-repo
pkg install -y opencv-python || true
pip install --upgrade yt-dlp
pip install --no-deps -e "$(cd "$(dirname "$0")/.." && pwd)"
echo "Installed. Run: typomorph --help"
