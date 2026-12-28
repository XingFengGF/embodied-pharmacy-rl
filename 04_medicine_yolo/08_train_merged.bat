@echo off
pushd "%~dp0"

echo ============================================================
echo   Train on merged public datasets (A: medicine_box + D: medicine_bottle)
echo   Data : medicine_merged/data.yaml
echo   Model: YOLO11s pretrained, fresh start (no resume)
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" call "%~dp000_setup_env.bat"
call "%~dp0_env.bat"
if errorlevel 1 goto fail

if not exist "medicine_merged\data.yaml" (
    echo [FAIL] medicine_merged\data.yaml not found.
    echo        Run  pipeline\merge.py  first.
    goto fail
)

"%PY%" "%ROOT%\pipeline\fix_paths.py"
if errorlevel 1 goto fail

echo.
echo Old weights were backed up to models\checkpoints\backup_before_merged\
echo Starting fresh training from yolo11s.pt ...
echo.

"%PY%" "%ROOT%\scripts\train.py" --data "medicine_merged\data.yaml" --fresh --name merged_a_d %*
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
