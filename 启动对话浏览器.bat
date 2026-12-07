@echo off
chcp 65001 >nul
title ZCode Chat Viewer
cd /d "%~dp0"
where python >nul 2>nul
if not errorlevel 1 (
  python server.py %*
  goto :done
)
where py >nul 2>nul
if not errorlevel 1 (
  py -3 server.py %*
  goto :done
)
echo [!] Python was not found.
echo     Install Python 3.9 or newer from https://www.python.org/downloads/
echo     and tick "Add python.exe to PATH" during setup. Then run this file again.
pause
exit /b 1
:done
if errorlevel 1 (
  echo.
  echo The viewer stopped with an error. See the messages above.
  pause
)
