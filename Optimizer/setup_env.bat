@echo off
set PYTHONDONTWRITEBYTECODE=1
cd /d "%~dp0"
echo ==========================================
echo Setting up Optimizer Virtual Environment
echo ==========================================

REM Standard Python
set PYTHON_EXE=python

echo Removing old broken .venv...
if exist .venv rmdir /s /q .venv

echo Creating new .venv...
"%PYTHON_EXE%" -m venv .venv

echo Activating .venv...
call .venv\Scripts\activate.bat

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing requirements...
pip install -r requirements.txt

echo.
echo ==========================================
echo Setup Complete! You can now run run_optim.bat
echo ==========================================
pause
