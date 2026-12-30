@echo off
rem Check the chain of the ledger, and say what waits to go to its online copy.
rem
rem Double click it, or drag a file onto it where it takes one. More options
rem can follow on a command line:  ledger.bat --help
setlocal
cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -m holocore.provenance ledger
echo.
"%PY%" -m holocore.ledger_online status
pause
exit /b
