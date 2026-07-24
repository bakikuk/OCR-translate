@echo off
chcp 65001 >nul
cd /d "%~dp0"
title SoftSub — Hardsub Extractor

REM Prefer portable ffmpeg next to this script
if exist "%~dp0bin\ffmpeg.exe" set "PATH=%~dp0bin;%PATH%"

where python >nul 2>&1
if errorlevel 1 (
  echo ERROR: Python not found.
  echo Install Python 3.10+ and check "Add python.exe to PATH".
  echo Then run Install.bat once.
  echo.
  pause
  exit /b 1
)

python -c "import cv2, deep_translator; from rapidocr import RapidOCR" >nul 2>&1
if errorlevel 1 (
  echo Missing packages. Running Install.bat first...
  echo.
  call "%~dp0Install.bat"
  if errorlevel 1 exit /b 1
)

python -c "from extract_hardsubs import find_ff_tool; find_ff_tool('ffmpeg'); find_ff_tool('ffprobe')" >nul 2>&1
if errorlevel 1 (
  echo.
  echo FFmpeg not found. SoftSub needs FFmpeg even without a GPU.
  echo Run Install-FFmpeg.bat  OR put ffmpeg.exe + ffprobe.exe in .\bin\
  echo.
  call "%~dp0Install-FFmpeg.bat"
)

python "%~dp0hardsub_gui.py"
if errorlevel 1 (
  echo.
  echo SoftSub exited with an error.
  pause
)
