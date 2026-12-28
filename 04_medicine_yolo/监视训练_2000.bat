@echo off
pushd "%~dp0"

call "%~dp0_env.bat" >nul 2>nul

echo Opening live monitor for the 2000-image training run ...
echo Press Ctrl+C to exit monitor only (training keeps running).
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\monitor_training.ps1" -IntervalSec 5 -DatasetYaml "%ROOT%\configs\data_2000.yaml" -DefaultCkptDir "%ROOT%\models\checkpoints_2000"

echo.
echo Monitor exited.
popd
pause
exit /b 0
