@echo off
pushd "%~dp0"

echo ============================================================
echo   Fetch CUDA torch wheels into wheels\ (needs internet once)
echo   Run this on a PC with internet before copying to an offline PC.
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" goto noenv
call "%~dp0_env.bat"
if errorlevel 1 goto noenv

echo Removing CPU-only torch wheels from wheels\ ...
del /q "wheels\torch-2.6.0-cp312-cp312-win_amd64.whl" 2>nul
del /q "wheels\torchvision-0.21.0-cp312-cp312-win_amd64.whl" 2>nul

echo Downloading CUDA 12.4 wheels from domestic mirror (Aliyun + Tsinghua) ...
"%PY%" -m pip download torch==2.6.0+cu124 torchvision==0.21.0+cu124 --find-links https://mirrors.aliyun.com/pytorch-wheels/cu124/ -i https://pypi.tuna.tsinghua.edu.cn/simple -d wheels
if errorlevel 1 goto fail

echo Installing CUDA torch into local .venv ...
"%PY%" -m pip install --force-reinstall torch==2.6.0+cu124 torchvision==0.21.0+cu124 --find-links https://mirrors.aliyun.com/pytorch-wheels/cu124/ -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 goto fail

"%PY%" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo.
echo [OK] wheels\ now contains CUDA torch wheels. Copy the folder to the training PC.
popd
pause
exit /b 0

:noenv
echo [ERROR] .venv not usable. Run 00_setup_env.bat first.
popd
pause
exit /b 1

:fail
echo.
echo [ERROR] Download or install failed. Check internet connection.
popd
pause
exit /b 1
