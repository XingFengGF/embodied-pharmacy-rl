@echo off
pushd "%~dp0"

echo ============================================================
echo   FIX CUDA (RTX 5060) + RESUME merged training
echo   - Step 1: check torch supports this GPU (sm_120)
echo   - Step 2: if not, install torch/torchvision cu128
echo   - Step 3: fix paths + resume from last.pt
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [FAIL] .venv not found. Run 00_setup_env.bat first.
    goto fail
)

call "%~dp0_env.bat"
if errorlevel 1 goto fail

if not exist "models\checkpoints\last.pt" (
    echo [FAIL] last.pt not found. No checkpoint to resume from.
    goto fail
)

echo [1/4] Checking torch support for this GPU ...
"%PY%" -c "import torch,sys; archs=torch.cuda.get_arch_list(); sys.exit(0 if any('sm_120' in a for a in archs) else 1)"
if not errorlevel 1 goto prepare

echo [2/4] Installing torch/torchvision cu128 (RTX 50 series support) ...
echo       Download is large (~2.5 GB). Keep network on, this may take a while.
"%PY%" -m pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto fail

:prepare
echo.
echo [3/4] Fixing paths for this machine ...
"%PY%" "%ROOT%\pipeline\prepare_resume.py"
if errorlevel 1 goto fail

echo.
echo [4/4] Resuming training from last.pt ...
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
