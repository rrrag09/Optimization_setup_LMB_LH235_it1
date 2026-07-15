@echo off
echo Generating latest live report...
python generate_report.py
start simulation_summary.html
