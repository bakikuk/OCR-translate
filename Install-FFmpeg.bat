@echo off
chcp 65001 >nul
cd /d "%~dp0"
title SoftSub — Install FFmpeg (optional helper)

echo.
echo SoftSub needs FFmpeg (CPU only — no GPU required).
echo.
echo Option A: winget (recommended)
echo Option B: manual zip into .\bin\
echo.

where winget >nul 2>&1
if not errorlevel 1 (
  echo Installing FFmpeg via winget...
  winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
  if errorlevel 1 (
    echo winget install failed. Use Option B below.
  ) else (
    echo.
    echo Done. Close and reopen SoftSub.bat so PATH refreshes.
    echo.
    pause
    exit /b 0
  )
)

echo.
echo Option B — manual:
echo 1. Download: https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip
echo 2. Extract
echo 3. Copy ffmpeg.exe and ffprobe.exe into:
echo    %~dp0bin\
echo.
if not exist "%~dp0bin" mkdir "%~dp0bin"
explorer "%~dp0bin"
echo.
pause
