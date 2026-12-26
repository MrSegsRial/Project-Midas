@echo off
cd /d "%~dp0"
if not exist .venv-sentinel\Scripts\python.exe call INSTALL_SENTINEL.bat
.venv-sentinel\Scripts\python.exe lab.py import incoming\lab
pause
