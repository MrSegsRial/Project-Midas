@echo off
cd /d "%~dp0"
.venv-sentinel\Scripts\python.exe -m sentinel watch --every 1800
