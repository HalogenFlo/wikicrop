@echo off
chcp 65001 >nul
title WikiCrop-KG Server (http://127.0.0.1:8000)
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"

echo ============================================================
echo   Dang khoi dong WikiCrop-KG tai http://127.0.0.1:8000
echo   Giu cua so nay mo de he thong chay lien tuc.
echo   Nhan Ctrl+C hoac dong cua so de tat may chu.
echo ============================================================
echo.

python -m wikicrop_kg.cli serve --host 127.0.0.1 --port 8000

echo.
echo May chu da dung. Nhan phim bat ky de dong cua so...
pause >nul
