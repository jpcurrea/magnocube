@echo off
rem The stimulus on a phone, or on anything else with a browser: this
rem computer tracks the fly and serves a page that draws the stimulus.
rem Open the address that it prints on the phone.
rem
rem Drag a description (a json file of web_experiments, or one made by
rem build.bat) onto it, or give it on a command line with more options:
rem   phone.bat web_experiments\starfield.json --camera auto
rem No camera is used unless --camera names one (auto, dummy, a video
rem file): the fly is held still and the heading is 0.
rem Without a description it shows the revolving bar to a synthetic fly.
setlocal
cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
rem PLACEHOLDER(user): what this starts when nothing is given is my choice
if "%~1"=="" goto none
"%PY%" run_web.py %*
goto done
:none
"%PY%" run_web.py web_experiments\revolving_bar.json --camera dummy-saccades
:done
if errorlevel 1 pause
