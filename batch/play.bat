@echo off
rem Play a recording back: its video, its headings and its stimulus.
rem Drag an h5 file onto this, or start it without one to be asked.
rem The data file of a run on a phone (..._web.h5) opens in the browser.
rem
rem Double click it, or drag a file onto it where it takes one. More options
rem can follow on a command line:  play.bat --help
setlocal
cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" run_gui.py --play %*
if errorlevel 1 pause
