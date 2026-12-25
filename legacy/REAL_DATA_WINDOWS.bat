@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Run START_WINDOWS.bat first. & pause & exit /b 1)
.venv\Scripts\python.exe midas.py demo || goto fail
for /f "delims=" %%D in ('dir /b /ad /o-n runs\BTCUSDT') do if exist "runs\BTCUSDT\%%D\dashboard.html" (
 start "" "runs\BTCUSDT\%%D\dashboard.html"
 goto done
)
:fail
echo Stopped. Check your connection and the error above. Re-run to reuse verified downloads.
:done
pause
