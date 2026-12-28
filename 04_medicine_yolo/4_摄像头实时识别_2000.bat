@echo off
pushd "%~dp0"

echo ============================================================
echo   Medicine YOLO - Live camera detection (v2 clean/augmented + curated real)
echo   Classes: 0 bottle, 1 box, 2 cabinet, 3 gripper
echo ============================================================

if not exist ".venv\Scripts\python.exe" call "%~dp000_setup_env.bat"
call "%~dp0_env.bat"
if errorlevel 1 goto fail

if not exist "models\checkpoints_mixed_v2\best.pt" (
    echo.
    echo [ERROR] models\checkpoints_mixed_v2\best.pt not found.
    echo         Run the v2 fine-tune bat first.
    popd
    pause
    exit /b 1
)

echo Controls: q/ESC quit / p pause / s save frame + JSON
echo ============================================================
echo.

rem -- If --camera is already passed, skip the menu --
echo %* | findstr /i /c:"--camera" >nul
if not errorlevel 1 goto run_with_args

echo Scanning available cameras...
"%PY%" "%ROOT%\inference\live_camera.py" --list-cameras
echo.
set "CAMIDX="
set /p "CAMIDX=Select camera index (Enter=1 for RGB camera): "
if not defined CAMIDX set "CAMIDX=1"
set "CAMARGS=--camera %CAMIDX% %*"
goto run

:run_with_args
set "CAMARGS=%*"

:run
echo.
"%PY%" "%ROOT%\inference\live_camera.py" --weights "%ROOT%\models\checkpoints_mixed_v2\best.pt" --save-dir "%ROOT%\results\predictions\live_2000" %CAMARGS%
if errorlevel 1 goto fail

echo.
echo Camera closed.
popd
pause
exit /b 0

:fail
echo.
echo [FAILED] See message above.
popd
pause
exit /b 1
