@echo off
rem Run experiments on the rig, from the one window.
rem The camera, the viewport, the DAQ, the archive and the online ledger
rem come from holocube_settings.ini (see holocube_settings.example.ini).
rem
rem Double click it, or drag a file onto it where it takes one. More options
rem can follow on a command line:  rig.bat --help
setlocal
cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if not exist holocube_settings.ini echo There is no holocube_settings.ini, so the built-in defaults are used. See holocube_settings.example.ini
"%PY%" run_gui.py %*
if errorlevel 1 pause
