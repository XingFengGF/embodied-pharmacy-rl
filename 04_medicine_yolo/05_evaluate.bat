@echo off
pushd "%~dp0"

echo ============================================================
echo   Medicine YOLO - Test split evaluation
echo ============================================================

if not exist ".venv\Scripts\python.exe" call "%~dp000_setup_env.bat"
call "%~dp0_env.bat"
if errorlevel 1 goto fail

"%PY%" "%ROOT%\pipeline\fix_paths.py"
if errorlevel 1 goto fail

"%PY%" "%ROOT%\scripts\evaluate.py" %*
if errorlevel 1 goto fail

echo.
echo Report: results\metrics\test_report.json
popd
pause
exit /b 0

:fail
echo.
echo [FAILED] See message above.
popd
pause
exit /b 1
