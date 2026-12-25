@echo off
setlocal
cd /d "%~dp0"
:menu
echo.
echo 1. Open the 2025 comparison
echo 2. Open the 2024 trial
echo 3. Install NumPy and benchmark BTC and gold on this CPU
echo 4. Exit
choice /c 1234 /n /m "Choose 1, 2, 3 or 4 "
if errorlevel 4 exit /b 0
if errorlevel 3 goto replay
if errorlevel 2 goto trial
start "" "results\walk\comparison.html"
goto menu
:trial
start "" "results\trial\comparison.html"
goto menu
:replay
where python >nul 2>&1 || (echo Install Python 3.12 64-bit with Add to PATH. & pause & exit /b 1)
if not exist .lite\Scripts\python.exe python -m venv .lite || goto error
.lite\Scripts\python.exe -m pip install -r requirements-lite.txt || goto error
.lite\Scripts\python.exe benchmark_local.py || goto error
pause
goto menu
:error
echo See the error above.
pause
exit /b 1
