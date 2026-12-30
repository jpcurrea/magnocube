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
rem Without a description it loads every experiment for the phone: those
rem of web_experiments and the two that were run on the phone before
rem (facilitation and the m-sequence test). Type a number to run one.
setlocal
cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
rem a folder stands for every json file in it
if "%~1"=="" goto none
"%PY%" run_web.py %*
goto done
:none
"%PY%" run_web.py web_experiments past_experiments\facilitation_phone.json past_experiments\mseq_test_phone.json
:done
if errorlevel 1 pause
