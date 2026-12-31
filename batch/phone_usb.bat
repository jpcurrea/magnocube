@echo off
rem The stimulus on a phone over its USB cable, with no network and no
rem SIM card. The Android tool adb hands a port of the phone to this
rem computer through the cable, so the phone opens the page at
rem   http://localhost:8770/
rem
rem Once, on the phone: Settings, About phone, Software information, tap
rem "Build number" seven times. Then Settings, Developer options, turn on
rem "USB debugging". Plug the phone in and allow this computer when the
rem phone asks.
rem
rem Drag a description (a json file) onto this, or give it on a command
rem line with more options, as for phone.bat:
rem   phone_usb.bat web_experiments\starfield.json --camera auto
rem No camera is used unless --camera names one (auto, dummy, a video
rem file): the fly is held still and the heading is 0.
rem Without a description it loads every experiment for the phone: those
rem of web_experiments and the two that were run on the phone before
rem (facilitation and the m-sequence test). Type a number to run one.
rem Type full to put the page of the phone in full screen from here (it
rem opens the page on the phone first if it is not open), and p for a
rem preview in the browser of this computer.
setlocal
cd /d "%~dp0.."
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
rem not 8765: another program on this computer may have that port for itself
set "PORT=8770"
rem adb: on the path, or where winget puts it (winget install Google.PlatformTools)
set "ADB=adb"
where adb >nul 2>nul
if errorlevel 1 set "ADB=%LOCALAPPDATA%\Microsoft\WinGet\Packages\Google.PlatformTools_Microsoft.Winget.Source_8wekyb3d8bbwe\platform-tools\adb.exe"
"%ADB%" version >nul 2>nul
if errorlevel 1 goto noadb
"%ADB%" reverse tcp:%PORT% tcp:%PORT% >nul
if errorlevel 1 goto nophone
echo.
echo The phone is connected by USB. Open this address in its browser:
echo     http://localhost:%PORT%/
echo.
rem a folder stands for every json file in it
if "%~1"=="" goto none
"%PY%" run_web.py %* --port %PORT% --local --adb "%ADB%"
goto done
:none
"%PY%" run_web.py web_experiments past_experiments\facilitation_phone.json past_experiments\mseq_test_phone.json --port %PORT% --local --adb "%ADB%"
goto done
:noadb
echo.
echo adb was not found. Install it with:  winget install Google.PlatformTools
echo and open a new terminal.
pause
exit /b 1
:nophone
echo.
echo The phone did not answer over USB. Check that it is plugged in, that
echo "USB debugging" is on in its Developer options, and that you allowed
echo this computer on the phone. With one phone ready, the list below has
echo one line that ends in "device":
echo.
"%ADB%" devices
pause
exit /b 1
:done
if errorlevel 1 pause
