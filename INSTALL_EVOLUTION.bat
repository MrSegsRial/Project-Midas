@echo off
setlocal
cd /d "%~dp0"
if not exist .venv-sentinel\Scripts\python.exe python -m venv .venv-sentinel
if errorlevel 1 goto fail
.venv-sentinel\Scripts\python.exe -m pip install -r requirements-lite.txt -r requirements-sentinel.txt
if errorlevel 1 goto fail
echo Ready. Run RUN_EVOLUTION.bat.
exit /b 0
:fail
echo Install 64-bit Python 3.12 with Add python.exe to PATH and check internet access.
pause
exit /b 1
