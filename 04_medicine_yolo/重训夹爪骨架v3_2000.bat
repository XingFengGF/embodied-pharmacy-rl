@echo off
pushd "%~dp0"

echo ============================================================
echo   Pose v3 (domain-adapted): pose + degraded sim + negatives
echo   Dataset: E:\...\matrix_pharmacy\datasets\pose_gripper_v3
echo   Base: models\checkpoints_pose_v2\best.pt
echo   Output: models\checkpoints_pose_v3
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" call "%~dp000_setup_env.bat"
call "%~dp0_env.bat"
if errorlevel 1 goto fail

if not exist "models\checkpoints_pose_v2\best.pt" goto fail_base
if not exist "configs\train_config_pose_v3.yaml" goto fail

if exist "runtime\pause.flag" del /q "runtime\pause.flag"
if not exist "models\checkpoints_pose_v3" mkdir "models\checkpoints_pose_v3"

"%PY%" "%ROOT%\scripts\train.py" --config "%ROOT%\configs\train_config_pose_v3.yaml" --data "E:\具身智能项目、\matrix_pharmacy\datasets\pose_gripper_v3\data.yaml" --model "%ROOT%\models\checkpoints_pose_v2\best.pt" --ckpt-dir "%ROOT%\models\checkpoints_pose_v3" --name pharmacy_pose_v3 %*
if errorlevel 1 goto fail

echo.
echo [DONE] best.pt / last.pt saved in models\checkpoints_pose_v3\
popd
pause
exit /b 0

:fail_base
echo [FAILED] models\checkpoints_pose_v2\best.pt not found.
goto fail
:fail
echo.
echo [FAILED] See message above.
popd
pause
exit /b 1
