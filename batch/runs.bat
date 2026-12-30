@echo off
rem List the newest runs in the database: who, when, which experiment,
rem which version of its script.  runs.bat --last 100  for more, and
rem runs.bat --user sam --since 2026-12-01  to look for some.
rem
rem Double click it, or drag a file onto it where it takes one. More options
rem can follow on a command line:  runs.bat --help
setlocal
cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set "ARGS=%*"
if "%~1"=="" set "ARGS=--last 20"
"%PY%" -m holocore.provenance query %ARGS%
pause
exit /b
