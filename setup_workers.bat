@echo on
REM ===========================================================================
REM setup_workers.bat -- ONE-TIME setup script
REM ===========================================================================
REM Copies the worker_sim.py script and its two small dependencies
REM (input_generator.py and data_extractor.py) into each remote Sim_files
REM directory listed in worker_dirs.txt.
REM
REM Run this ONCE per remote drive, after copying Sim_files\ there.
REM Run again only if worker_sim.py itself changes.
REM
REM Usage:
REM     cd D:\DATA\Reddy\Caspar\Optimization_setup_caspar_server
REM     setup_workers.bat
REM ===========================================================================
setlocal EnableDelayedExpansion

pushd "%~dp0"

set "WORKER_DIRS_FILE=%~dp0worker_dirs.txt"
set "WORKER_SIM=%~dp0Optimizer\simulation_interface\distributed\worker_sim.py"
set "WORKER_DAEMON=%~dp0Optimizer\simulation_interface\distributed\worker_daemon.py"
set "INPUT_GEN=%~dp0Optimizer\optimizer_core\input_generator.py"
set "DATA_EXT=%~dp0Optimizer\optimizer_core\data_extractor.py"

if not exist "%WORKER_DIRS_FILE%" (
    echo ERROR: worker_dirs.txt not found at %WORKER_DIRS_FILE%
    echo Create the file ^(one worker path per line^) and re-run.
    popd
    exit /b 1
)

if not exist "%WORKER_SIM%" (
    echo ERROR: worker_sim.py not found at %WORKER_SIM%
    popd
    exit /b 1
)

echo.
echo ==========================================================
echo   Setting up distributed Caspar workers
echo ==========================================================
echo Source worker_sim.py:    %WORKER_SIM%
echo Source input_generator:  %INPUT_GEN%
echo Source data_extractor:   %DATA_EXT%
echo Worker list:             %WORKER_DIRS_FILE%
echo.

set "WORKER_COUNT=0"
set "ERROR_COUNT=0"

for /f "usebackq tokens=* delims=" %%L in ("%WORKER_DIRS_FILE%") do (
    set "LINE=%%L"
    REM Skip empty lines and comments
    if not "!LINE!"=="" (
        if not "!LINE:~0,1!"=="#" (
            set "TARGET=!LINE!"
            echo --- Setting up worker: !TARGET! ---
            if not exist "!TARGET!" (
                echo   WARNING: target does not exist, skipping: !TARGET!
                set /a ERROR_COUNT+=1
            ) else (
                copy /Y "%WORKER_SIM%" "!TARGET!\worker_sim.py"     >nul && echo   + worker_sim.py      || set /a ERROR_COUNT+=1
                copy /Y "%WORKER_DAEMON%" "!TARGET!\worker_daemon.py" >nul && echo   + worker_daemon.py   || set /a ERROR_COUNT+=1
                copy /Y "%INPUT_GEN%" "!TARGET!\input_generator.py" >nul && echo   + input_generator.py || set /a ERROR_COUNT+=1
                copy /Y "%DATA_EXT%"  "!TARGET!\data_extractor.py"  >nul && echo   + data_extractor.py  || set /a ERROR_COUNT+=1
                set /a WORKER_COUNT+=1
            )
            echo.
        )
    )
)

echo ==========================================================
echo   Setup complete: !WORKER_COUNT! worker(s) staged, !ERROR_COUNT! error(s)
echo ==========================================================
echo.
echo Next steps:
echo   1. Edit input.txt and set: distributed.enabled: 1
echo   2. Verify each remote drive has:
echo        - Sim_files\T60_2850rpm_8bar_100d_base\
echo        - Sim_files\worker_sim.py
echo        - Sim_files\worker_daemon.py
echo        - Sim_files\input_generator.py
echo        - Sim_files\data_extractor.py
echo   3. From the parent dir, run:  run_opti.bat
echo.

popd
endlocal