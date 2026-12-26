@echo off
setlocal
cd /d "%~dp0"
if not exist .venv-sentinel\Scripts\python.exe call INSTALL_SENTINEL.bat
if errorlevel 1 exit /b 1
echo 1  Dashboard - saved data only
echo 2  Dashboard and automatic collection
echo 3  Download updates once
echo 4  Continuous collection only
echo Close this window or press Ctrl+C to stop.
choice /c 1234 /n
if errorlevel 4 (set "action=watch") else if errorlevel 3 (set "action=collect") else if errorlevel 2 (set "action=start --open") else set "action=serve --open"
.venv-sentinel\Scripts\python.exe -m sentinel %action%
pause
