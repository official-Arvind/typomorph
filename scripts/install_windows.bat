@echo off
setlocal
where ffmpeg >nul 2>&1
if errorlevel 1 (
  echo [!] ffmpeg not found on PATH. Install via: winget install Gyan.FFmpeg
)
python -m pip install --upgrade pip
python -m pip install -r "%~dp0..\requirements.txt"
python -m pip install --no-deps -e "%~dp0.."
echo Installed. Run: typomorph --help
endlocal
