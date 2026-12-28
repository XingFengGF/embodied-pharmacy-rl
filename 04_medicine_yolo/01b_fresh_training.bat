@echo off
pushd "%~dp0"

echo ============================================================
echo   Medicine YOLO - Fresh training (ignore checkpoint)
echo ============================================================
echo   WARNING: existing best.pt / last.pt will be overwritten.
echo   Back up models\checkpoints first if needed.
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" call "%~dp000_setup_env.bat"
call "%~dp0_env.bat"
if errorlevel 1 goto fail

if exist "runtime\pause.flag" del /q "runtime\pause.flag"

"%PY%" "%ROOT%\pipeline\fix_paths.py"
if errorlevel 1 goto fail

"%PY%" "%ROOT%\scripts\train.py" %* --fresh
if errorlevel 1 goto fail

echo.
echo [DONE] Fresh training finished.
popd
pause
exit /b 0

:fail
echo.
echo [FAILED] Check results\logs\*.log and runtime\status.json
popd
pause
exit /b 1
