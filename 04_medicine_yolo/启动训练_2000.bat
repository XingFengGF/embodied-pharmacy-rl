@echo off
pushd "%~dp0"

echo ============================================================
echo   Pharmacy YOLO - 2000-image 4-class dataset training
echo   Classes: 0 bottle, 1 box, 2 cabinet, 3 gripper
echo   Checkpoints: models\checkpoints_2000
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" call "%~dp000_setup_env.bat"
call "%~dp0_env.bat"
if errorlevel 1 goto fail

if not exist "configs\data_2000.yaml" (
    echo [ERROR] configs\data_2000.yaml not found.
    goto fail
)

if exist "runtime\pause.flag" del /q "runtime\pause.flag"
if not exist "models\checkpoints_2000" mkdir "models\checkpoints_2000"

if exist "models\checkpoints_2000\last.pt" (
    echo [RESUME] models\checkpoints_2000\last.pt found, continuing training.
) else (
    echo [START] Fresh training from pretrained YOLO11s on the new dataset.
)

echo.
echo Tip: use the pause bat to pause safely at epoch boundary.
echo      open the *_2000 monitor bat in another window for live status.
echo ============================================================
echo.

"%PY%" "%ROOT%\scripts\train.py" --data "%ROOT%\configs\data_2000.yaml" --ckpt-dir "%ROOT%\models\checkpoints_2000" --name pharmacy_2000 %*
if errorlevel 1 goto fail

echo.
echo [DONE] best.pt / last.pt saved in models\checkpoints_2000\
popd
pause
exit /b 0

:fail
echo.
echo [FAILED] Check results\logs\pharmacy_2000.log and runtime\status.json
popd
pause
exit /b 1
