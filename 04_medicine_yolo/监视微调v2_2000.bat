@echo off
pushd "%~dp0"
call "%~dp0_env.bat" >nul 2>nul
echo Opening live monitor for v2 fine-tune ...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\monitor_training.ps1" -IntervalSec 5 -DatasetYaml "%ROOT%\configs\data_mixed_v2.yaml" -DefaultCkptDir "%ROOT%\models\checkpoints_mixed_v2"
echo.
echo Monitor exited.
popd
pause
exit /b 0
