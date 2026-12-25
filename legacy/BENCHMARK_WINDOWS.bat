@echo off
cd /d "%~dp0"
python score.py examples\BTCUSDT --repeat 500
pause
