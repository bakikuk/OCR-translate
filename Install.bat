@echo off
chcp 65001 >nul
cd /d "%~dp0"
title SoftSub — Install dependencies

echo.
echo Installing SoftSub dependencies...
echo.

where python >nul 2>&1
if errorlevel 1 (
  echo ERROR: Python not found.
  echo Install Python 3.10+ from https://www.python.org/downloads/
  echo During setup, check "Add python.exe to PATH".
  echo.
  pause
  exit /b 1
)

python --version
echo.
echo Uninstalling old OCR package if present...
python -m pip uninstall -y rapidocr-onnxruntime >nul 2>&1

python -m pip install --upgrade pip
python -m pip install -r "%~dp0requirements.txt"

if errorlevel 1 (
  echo.
  echo Install failed.
  pause
  exit /b 1
)

echo.
echo Verifying...
python -c "import cv2; from rapidocr import RapidOCR; import deep_translator; print('OK: cv2 + rapidocr + translator')"
if errorlevel 1 (
  echo Verify failed.
  pause
  exit /b 1
)

echo.
echo Done. You can now run SoftSub.bat
echo.
pause
