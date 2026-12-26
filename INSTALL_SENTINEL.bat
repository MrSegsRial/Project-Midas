@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>&1 || (echo Install 64-bit Python 3.12 and select Add Python to PATH. & pause & exit /b 1)
if not exist .venv-sentinel\Scripts\python.exe python -m venv .venv-sentinel || goto fail
.venv-sentinel\Scripts\python.exe -m pip install -r requirements-sentinel.txt || goto fail
echo Installed. Open RUN_SENTINEL.bat to begin.
pause
exit /b 0
:fail
echo Setup failed. Check Python and internet access.
pause
exit /b 1
