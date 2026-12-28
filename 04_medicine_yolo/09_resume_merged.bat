@echo off
pushd "%~dp0"

echo ============================================================
echo   RESUME merged training (medicine_box + medicine_bottle)
echo   - Works on any PC / drive: paths are auto-fixed for this machine
echo   - Resumes from last.pt (optimizer + EMA + epoch preserved)
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [FAIL] .venv not found.
    echo        On the new PC, copy the ENTIRE medicine_yolo folder
    echo        including the .venv directory, then run this again.
    goto fail
)

call "%~dp0_env.bat"
if errorlevel 1 goto fail

if not exist "models\checkpoints\last.pt" (
    echo [FAIL] last.pt not found. No checkpoint to resume from.
    goto fail
)

echo [1/2] Fixing paths for this machine ...
"%PY%" "%ROOT%\pipeline\prepare_resume.py"
if errorlevel 1 goto fail

echo.
echo [2/2] Resuming training from last.pt ...
echo       (Run 03_monitor_training.bat in another window for live status)
echo.
"%PY%" "%ROOT%\scripts\train.py" --data "medicine_merged\data.yaml" --name merged_a_d %*
if errorlevel 1 goto fail

echo.
echo [DONE] Training finished. best.pt / last.pt in models\checkpoints\
popd
pause
exit /b 0

:fail
echo.
echo [FAILED] Check results\logs\*.log and runtime\status.json
popd
pause
exit /b 1
