@echo off
set PYTHONDONTWRITEBYTECODE=1
cd /d "%~dp0"
call .venv\Scripts\activate.bat
.venv\Scripts\python.exe -m optimizer_core.entry