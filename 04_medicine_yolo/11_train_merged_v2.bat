@echo off
pushd "%~dp0"

echo ============================================================
echo   Train v2: medicine_box + REAL medicine_bottle (F + G)
echo   Data : medicine_merged_v2\data.yaml
echo   Model: YOLO11s pretrained, fresh start (no resume)
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" call "%~dp000_setup_env.bat"
call "%~dp0_env.bat"
if errorlevel 1 goto fail

if not exist "medicine_merged_v2\data.yaml" (
    echo [FAIL] medicine_merged_v2\data.yaml not found.
    echo        Run  python pipeline\merge_v2.py  first.
    goto fail
)

echo [1/2] Fixing paths for this machine ...
"%PY%" "%ROOT%\pipeline\fix_paths.py"
if errorlevel 1 goto fail

echo.
echo [2/2] Fresh training from yolo11s.pt ...
echo       (Run 03_monitor_training.bat in another window to watch progress)
echo.

"%PY%" "%ROOT%\scripts\train.py" --data "medicine_merged_v2\data.yaml" --fresh --name merged_v2 %*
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
