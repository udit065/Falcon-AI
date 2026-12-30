@echo off
rem Starts Falcon AI: live prices, repeated scans, Telegram alerts and the dashboard.
rem Double-click this file and leave its window open. Close the window to stop everything.
rem The first time, it sets everything up in the .venv folder next to it.
setlocal
cd /d "%~dp0"
title Falcon AI
rem --unattended: nobody is there to press a key, so it tries again instead of asking.
set "ALONE="
if "%~1"=="--unattended" set "ALONE=1"

:begin
if exist ".venv\Scripts\python.exe" goto install

set "PY="
py -3 -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>&1
if not errorlevel 1 set "PY=py -3"
if defined PY goto create
python -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>&1
if not errorlevel 1 set "PY=python"
if defined PY goto create
echo Falcon AI needs Python 3.12 or newer, and it is not on this computer yet.
echo.
echo 1. Get it from https://www.python.org/downloads/
echo 2. In its installer, tick "Add python.exe to PATH".
echo 3. Double-click this file again.
echo.
if defined ALONE exit /b 1
pause
exit /b 1

:create
echo Setting up Falcon AI for the first time...
%PY% -m venv .venv
if errorlevel 1 goto failed

:install
rem Installs again only when the list of needed packages has changed.
fc /b pyproject.toml ".venv\installed-all.toml" >nul 2>&1
if not errorlevel 1 goto start
echo Downloading what Falcon needs. This can take a few minutes.
".venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check -e ".[web,stream]"
if errorlevel 1 goto failed
copy /y pyproject.toml ".venv\installed-all.toml" >nul

:start
".venv\Scripts\python.exe" -m falcon.start %*
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo Something went wrong. The lines above say what.
if not defined ALONE goto ask
echo Trying again in a minute.
ping -n 61 127.0.0.1 >nul
goto begin

:ask
pause
exit /b 1
