@echo off
rem Make playback files for recordings that magnocube made: drag a folder
rem of recordings (or one h5 file) onto this. The recordings are only
rem read; the new files go into a folder "playback" next to them.
rem
rem More options can follow on a command line:  old_recordings.bat --help
setlocal
cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if "%~1"=="" goto none
"%PY%" -m holocore.old_recordings %*
goto done
:none
echo Drag a folder of recordings onto this file, or give it on a command line.
:done
pause
