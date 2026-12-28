@echo off
pushd "%~dp0"

echo ============================================================
echo   Medicine YOLO - Live camera detection
echo ============================================================

if not exist ".venv\Scripts\python.exe" call "%~dp000_setup_env.bat"
call "%~dp0_env.bat"
if errorlevel 1 goto fail

if not exist "models\checkpoints\best.pt" (
    echo.
    echo [INFO] models\checkpoints\best.pt not found.
    echo         Train the model first with 01_start_training.bat
    popd
    pause
    exit /b 1
)

echo Controls: q quit / p pause / s save frame + JSON
echo ============================================================
echo.

rem -- Camera selection: skip menu if --camera already passed --
echo %* | findstr /i /c:"--camera" >nul
if not errorlevel 1 goto run_with_args

echo Scanning available cameras...
"%PY%" "%ROOT%\inference\live_camera.py" --list-cameras
echo.
set "CAMIDX="
set /p "CAMIDX=Select camera index (Enter=0): "
if not defined CAMIDX set "CAMIDX=0"
set "CAMARGS=--camera %CAMIDX% %*"
goto run

:run_with_args
set "CAMARGS=%*"

:run
echo.
"%PY%" "%ROOT%\inference\live_camera.py" %CAMARGS%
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
