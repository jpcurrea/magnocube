@echo off
rem Try things at a desk: a synthetic fly that turns in saccades, in a window.
rem Nothing of the rig is used, and the data go into desk_data, apart from
rem the data of the rig.
rem
rem Double click it, or drag a file onto it where it takes one. More options
rem can follow on a command line:  desk.bat --help
setlocal
cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
rem PLACEHOLDER(user): desk_viewport.config and the folder desk_data are my choices
"%PY%" run_gui.py --no-settings --camera dummy-saccades --wings --viewport desk_viewport.config --data desk_data %*
if errorlevel 1 pause
