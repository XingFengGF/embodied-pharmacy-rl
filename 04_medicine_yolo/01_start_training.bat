@echo off
pushd "%~dp0"

echo ============================================================
echo   Medicine YOLO - Start / Auto-resume training
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" call "%~dp000_setup_env.bat"
call "%~dp0_env.bat"
if errorlevel 1 goto fail

if not exist "datasets\images\train" (
    echo [WARN] datasets\images\train not found.
    echo        Run  scripts\split_dataset.py  first.
    echo.
)

if exist "runtime\pause.flag" del /q "runtime\pause.flag"

rem -- repair paths + checkpoint paths for THIS machine/drive --
"%PY%" "%ROOT%\pipeline\fix_paths.py" --ckpt
if errorlevel 1 goto fail

if exist "models\checkpoints\last.pt" (
    echo [RESUME] last.pt found, continuing from checkpoint.
    echo          To start from scratch use 01b_fresh_training.bat
) else (
    echo [START] No last.pt, training from pretrained YOLO11s.
)

echo.
echo Tip: run 02_pause_training.bat to pause safely at epoch boundary.
echo      run 03_monitor_training.bat in another window for live status.
echo ============================================================
echo.

"%PY%" "%ROOT%\scripts\train.py" %*
if errorlevel 1 goto fail

echo.
echo [DONE] best.pt / last.pt saved in models\checkpoints\
popd
pause
exit /b 0

:fail
echo.
echo [FAILED] Check results\logs\*.log and runtime\status.json
popd
pause
exit /b 1
