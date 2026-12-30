@echo off
rem Put an experiment together from forms.
rem
rem Double click it, or drag a file onto it where it takes one. More options
rem can follow on a command line:  build.bat --help
setlocal
cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" run_gui.py --build %*
if errorlevel 1 pause
