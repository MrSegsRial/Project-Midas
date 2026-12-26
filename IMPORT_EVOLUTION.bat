@echo off
setlocal
cd /d "%~dp0"
if not exist .venv-sentinel\Scripts\python.exe call INSTALL_EVOLUTION.bat
if errorlevel 1 exit /b 1
if "%~1"=="" (
 .venv-sentinel\Scripts\python.exe import7.py
) else (
 .venv-sentinel\Scripts\python.exe import7.py "%~1"
)
pause
