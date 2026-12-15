@echo off
cd /d "%~dp0"
python tools\map_maker_gui.py %*
if errorlevel 1 pause
