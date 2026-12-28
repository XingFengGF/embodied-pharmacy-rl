@echo off
pushd "%~dp0"

rem -- heal local paths silently so status/log paths are valid --
call "%~dp0_env.bat" >nul 2>nul

echo Opening live monitor ... Press Ctrl+C to exit monitor only.
echo Training process is NOT stopped by exiting the monitor.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\monitor_training.ps1" -IntervalSec 5

echo.
echo Monitor exited.
popd
pause
exit /b 0
