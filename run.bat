@echo off
chcp 65001 >nul
echo ==================================================
echo   Radar Tracking & Classification System
echo ==================================================

REM Check virtual environment
if not exist "venv" (
    echo [*] Creating Python virtual environment 'venv'...
    py -m venv venv
    if errorlevel 1 (
        echo [!] Failed to create venv. Please confirm Python is installed on your path.
        pause
        exit /b
    )
)

echo [*] Verifying and installing dependencies...
.\venv\Scripts\pip install -r Requirments.txt

echo [*] Running 3D simulation tracker...
.\venv\Scripts\python run_demo.py

echo [*] Running 2D video tracker module...
.\venv\Scripts\python video_tracker.py

echo [*] Starting Edge Computing Backend (Flask)...
echo [*] Automatically launching Dashboard at http://127.0.0.1:5000 
start http://127.0.0.1:5000

.\venv\Scripts\python app.py

echo ==================================================
echo   Simulation Complete. View Dashboard in Browser.
echo ==================================================
pause
