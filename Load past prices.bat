@echo off
rem Loads past stock lists, stock prices and option prices, which takes days in all.
rem Double-click this file. Close the window to stop; the next time it goes on from there.
rem It can run beside "Open Falcon.bat", which sets Falcon up the first time.
setlocal
cd /d "%~dp0"
title Falcon AI: past prices
if exist ".venv\Scripts\python.exe" goto start
echo Double-click "Open Falcon.bat" once first. It sets Falcon up.
pause
exit /b 1

:start
".venv\Scripts\python.exe" -m falcon.backtest past %*
echo.
pause
