@echo off
pushd "%~dp0"

echo ============================================================
echo   Fine-tune 4-class YOLO with synthetic + FULL old real data
echo   Base: models\checkpoints_2000\best.pt
echo   Output: models\checkpoints_mixed_full
echo   Real train: 6605 images, sim train: 1400 images
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" call "%~dp000_setup_env.bat"
call "%~dp0_env.bat"
if errorlevel 1 goto fail

if not exist "models\checkpoints_2000\best.pt" (
    echo [ERROR] base model models\checkpoints_2000\best.pt not found.
    goto fail
)
if not exist "configs\data_mixed_real_full.yaml" (
    echo [ERROR] configs\data_mixed_real_full.yaml not found.
    goto fail
)
if not exist "datasets\real_full_newclass\images\train" (
    echo [ERROR] full remapped real dataset not found. Run scripts\prepare_real_full_mix.py first.
    goto fail
)

if exist "runtime\pause.flag" del /q "runtime\pause.flag"
if not exist "models\checkpoints_mixed_full" mkdir "models\checkpoints_mixed_full"

if exist "models\checkpoints_mixed_full\last.pt" (
    echo [RESUME] models\checkpoints_mixed_full\last.pt found, continuing fine-tune.
) else (
    echo [START] Fine-tune from models\checkpoints_2000\best.pt on full mixed data.
)

"%PY%" "%ROOT%\scripts\train.py" --config "%ROOT%\configs\train_config_finetune_full.yaml" --data "%ROOT%\configs\data_mixed_real_full.yaml" --model "%ROOT%\models\checkpoints_2000\best.pt" --ckpt-dir "%ROOT%\models\checkpoints_mixed_full" --name pharmacy_mixed_full %*
if errorlevel 1 goto fail

echo.
echo [DONE] best.pt / last.pt saved in models\checkpoints_mixed_full\
popd
pause
exit /b 0

:fail
echo.
echo [FAILED] See message above.
popd
pause
exit /b 1
