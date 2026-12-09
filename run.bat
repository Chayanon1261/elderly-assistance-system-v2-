@echo off
title Elderly Assistance System (YOLO-Pose + OpenCV)
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Virtual environment not found. Creating .venv with Python 3.12...
    py -3.12 -m venv .venv
    if errorlevel 1 (
        echo [WARN] Python 3.12 not found, trying default python...
        python -m venv .venv
    )
    echo [INFO] Installing dependencies...
    .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\python.exe -m pip install -r requirements.txt
)

echo [INFO] Starting Elderly Assistance System...
.venv\Scripts\python.exe main.py %*
if errorlevel 1 (
    echo.
    echo [ERROR] Program exited with an error. See messages above.
    pause
)
