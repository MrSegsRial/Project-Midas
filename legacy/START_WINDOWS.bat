@echo off
setlocal
cd /d "%~dp0"
where python >nul 2>&1 || (echo Install 64-bit Python 3.12 with Add to PATH checked. & pause & exit /b 1)
python -c "import sys,struct; assert sys.version_info[:2] in [(3,11),(3,12)] and struct.calcsize('P') == 8" || (echo Use Python 3.11 or 3.12 64-bit. & pause & exit /b 1)
if not exist .venv\Scripts\python.exe python -m venv .venv || goto fail
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements-cpu.txt || goto fail
"%PY%" -m unittest discover || goto fail
"%PY%" midas.py smoke || goto fail
for /f "delims=" %%D in ('dir /b /ad /o-n runs\SYNTHETIC_TEST') do if exist "runs\SYNTHETIC_TEST\%%D\dashboard.html" (
 start "" "runs\SYNTHETIC_TEST\%%D\dashboard.html"
 goto done
)
:done
echo Synthetic smoke test complete. Use REAL_DATA_WINDOWS.bat for historical BTCUSDT.
pause
exit /b 0
:fail
echo Setup stopped. See error above.
pause
exit /b 1
