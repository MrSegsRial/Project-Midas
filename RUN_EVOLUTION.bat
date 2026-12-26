@echo off
setlocal
cd /d "%~dp0"
if not exist .venv-sentinel\Scripts\python.exe call INSTALL_EVOLUTION.bat
if errorlevel 1 exit /b 1
echo Select Evolution or visit http://127.0.0.1:8765/evolution
.venv-sentinel\Scripts\python.exe -m sentinel serve --open
pause
