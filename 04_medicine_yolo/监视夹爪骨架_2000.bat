@echo off
pushd "%~dp0"
call "%~dp0_env.bat" >nul 2>nul
echo Opening live monitor for gripper pose training ...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\monitor_training.ps1" -IntervalSec 5 -DatasetYaml "E:\具身智能项目、\matrix_pharmacy\datasets\pose_gripper_v2\data.yaml" -DefaultCkptDir "%ROOT%\models\checkpoints_pose_v2"
echo.
echo Monitor exited.
popd
pause
exit /b 0
