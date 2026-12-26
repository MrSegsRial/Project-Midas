@echo off
setlocal
cd /d "%~dp0"
if not exist .venv-sentinel\Scripts\python.exe call INSTALL_SENTINEL.bat
if errorlevel 1 exit /b 1
.venv-sentinel\Scripts\python.exe -m sentinel serve --open
pause
