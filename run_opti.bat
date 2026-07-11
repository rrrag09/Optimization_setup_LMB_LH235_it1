@echo off
cd /d "%~dp0"
call clean_sim_files.bat
call Optimizer\run_optim.bat