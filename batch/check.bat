@echo off
rem Check a recording against its seal and the ledger: drag an h5 file,
rem a video or a seal onto this.
rem
rem Double click it, or drag a file onto it where it takes one. More options
rem can follow on a command line:  check.bat --help
setlocal
cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if "%~1"=="" (
  echo Give a data file, a video or a seal:  check.bat data\exp\2026_12_24_13_30_21.h5
  pause
  exit /b 2
)
"%PY%" -m holocore.provenance verify %*
pause
exit /b
