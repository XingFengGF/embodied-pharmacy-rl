@echo off
pushd "%~dp0"

echo ============================================================
echo   Resume v2 training (medicine_box + REAL medicine_bottle)
echo   Data : medicine_merged_v2\data.yaml
echo   Mode : auto-resume from models\checkpoints\last.pt
echo   Works on any PC / drive letter.
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" call "%~dp000_setup_env.bat"
call "%~dp0_env.bat"
if errorlevel 1 goto fail

if not exist "medicine_merged_v2\data.yaml" (
    echo [FAIL] medicine_merged_v2\data.yaml not found.
    goto fail
)

echo [1/3] Fixing paths for this machine ...
"%PY%" "%ROOT%\pipeline\fix_paths.py"
if errorlevel 1 goto fail

echo [2/3] Checking checkpoint integrity after pause ...
"%PY%" "%ROOT%\pipeline\repair_ckpt.py"

rem -- repair_ckpt may swap in an epoch snapshot; localize its paths too --
"%PY%" "%ROOT%\pipeline\fix_paths.py" --ckpt
if errorlevel 1 goto fail

echo.
echo [3/3] Resuming merged_v2 (Ctrl+C / 02_pause_training.bat pauses safely) ...
echo.

set /a attempts=0
:run
set /a attempts+=1
echo ---------- Attempt %attempts% ----------
"%PY%" "%ROOT%\scripts\train.py" --data "medicine_merged_v2\data.yaml" --name merged_v2 %*
if not errorlevel 1 goto done

rem Transient NVIDIA driver fault (nvlddmkm / CUDA error): retry a few times.
findstr /C:"CUDA error" runtime\status.json >nul 2>&1
if errorlevel 1 goto fail
if %attempts% GEQ 4 goto fail
echo.
echo [WARN] CUDA / driver glitch. Retrying in 15s ...
timeout /t 15 /nobreak >nul
goto run

:done
echo.
echo [DONE] Training finished. best.pt / last.pt in models\checkpoints\
popd
pause
exit /b 0

:fail
echo.
echo [FAILED] Check results\logs\merged_v2.log and runtime\status.json
echo          If GPU driver crashed, reboot the laptop and run this bat again.
popd
pause
exit /b 1
