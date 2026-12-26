@echo off
cd /d "%~dp0"
if not exist .venv-history\Scripts\python.exe python -m venv .venv-history
.venv-history\Scripts\python.exe -m pip install -r requirements-base.txt || exit /b 1
for %%A in (BTCUSDT ETHUSDT XAUUSD EURUSD) do .venv-history\Scripts\python.exe history.py %%A
pause
