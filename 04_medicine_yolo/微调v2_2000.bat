@echo off
pushd "%~dp0"

echo ============================================================
echo   Fine-tune v2: cleaned/augmented synthetic + curated real
echo   Base: models\checkpoints_2000\best.pt
echo   Output: models\checkpoints_mixed_v2
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" call "%~dp000_setup_env.bat"
call "%~dp0_env.bat"
if errorlevel 1 goto fail

if not exist "models\checkpoints_2000\best.pt" goto fail
if not exist "configs\data_mixed_v2.yaml" goto fail

if exist "runtime\pause.flag" del /q "runtime\pause.flag"
if not exist "models\checkpoints_mixed_v2" mkdir "models\checkpoints_mixed_v2"

if exist "models\checkpoints_mixed_v2\last.pt" (
    echo [RESUME] models\checkpoints_mixed_v2\last.pt found.
) else (
    echo [START] Fine-tune v2 from models\checkpoints_2000\best.pt.
)

"%PY%" "%ROOT%\scripts\train.py" --config "%ROOT%\configs\train_config_v2.yaml" --data "%ROOT%\configs\data_mixed_v2.yaml" --model "%ROOT%\models\checkpoints_2000\best.pt" --ckpt-dir "%ROOT%\models\checkpoints_mixed_v2" --name pharmacy_mixed_v2 %*
if errorlevel 1 goto fail

echo.
echo [DONE] best.pt / last.pt saved in models\checkpoints_mixed_v2\
popd
pause
exit /b 0

:fail
echo.
echo [FAILED] See message above.
popd
pause
exit /b 1
