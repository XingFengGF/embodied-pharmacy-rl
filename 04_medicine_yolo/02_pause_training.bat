@echo off
pushd "%~dp0"

if not exist "runtime" mkdir "runtime"
type nul > "runtime\pause.flag"

echo ============================================================
echo   Safe pause requested
echo ============================================================
echo.
echo   Training will stop at the end of the current epoch:
echo     1. save best.pt / last.pt with optimizer + EMA + epoch state
echo     2. exit normally, logs kept in results\logs\
echo.
echo   Later, double-click 01_start_training.bat to resume.
echo ============================================================
echo.

popd
pause
exit /b 0
