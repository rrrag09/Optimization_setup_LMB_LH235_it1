@echo off
setlocal EnableDelayedExpansion

echo Cleaning up extra generated files...
pushd "%~dp0Sim_files"

echo Removing generated workspace directories (excluding 'IM' and folders ending with 'base')...
for /d %%D in (*) do (
    set "delete_dir=1"
    
    REM Skip 'IMs'
    if /I "%%~nxD"=="IMs" set "delete_dir=0"
    
    REM Skip folders ending with 'base'
    echo %%~nxD| findstr /i /e "base" >nul
    if !errorlevel! equ 0 set "delete_dir=0"
    
    if "!delete_dir!"=="1" (
        rd /s /q "%%D"
    )
)

echo Removing output and log files...
del /q /f *.f04 2>nul
del /q /f *.f06 2>nul
del /q /f *.op2 2>nul
del /q /f *.asg 2>nul
del /q /f *.dat 2>nul
del /q /f *.diag 2>nul
del /q /f *.log 2>nul
del /q /f *.png 2>nul
del /q /f *.html 2>nul
del /q /f extracted_erp_data.txt 2>nul

echo Removing Trial specific copies and python journals...
del /q /f Trial_*.sim 2>nul
del /q /f trial_*_opti.py 2>nul

echo Removing any cached python directories...
if exist __pycache__ rd /s /q __pycache__

echo Cleanup Complete! Base simulation files and IM folder have been kept intact.
popd
