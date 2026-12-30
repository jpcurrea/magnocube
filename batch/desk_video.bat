@echo off
rem Try things at a desk with a recorded video of a fly as the camera,
rem handed out at its own frame rate:  desk_video.bat fly.mp4
rem
rem Double click it, or drag a file onto it where it takes one. More options
rem can follow on a command line:  desk_video.bat --help
setlocal
cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if "%~1"=="" (
  echo Give a video file:  desk_video.bat fly.mp4
  pause
  exit /b 2
)
"%PY%" run_gui.py --no-settings --camera "%~1" --video-rate own --wings --viewport desk_viewport.config --data desk_data %2 %3 %4 %5 %6 %7 %8 %9
if errorlevel 1 pause
