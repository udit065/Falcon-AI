@echo off
rem Lets Windows wake this computer and start Falcon AI before the market opens, or stops that.
setlocal
cd /d "%~dp0"
title Falcon AI by itself
echo Falcon AI can start by itself at 8:00 from Monday to Friday.
echo.
echo   1  Turn it on
echo   2  Turn it off
echo   3  Change nothing
echo.
choice /c 123 /n /m "Type 1, 2 or 3: "
if errorlevel 3 exit /b 0
if errorlevel 2 (set "DO=off") else (set "DO=on")
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "falcon\start\windows_task.ps1" -Do %DO%
if errorlevel 1 echo That did not work. The lines above say why.
echo.
pause
