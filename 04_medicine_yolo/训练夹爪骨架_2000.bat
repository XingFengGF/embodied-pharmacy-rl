@echo off
pushd "%~dp0"

echo ============================================================
echo   Pose (gripper point+line skeleton) training
echo   Dataset: E:\...\matrix_pharmacy\datasets\pose_gripper_v2
echo   Base: models\pretrained\yolo11s-pose.pt
echo   Output: models\checkpoints_pose_v2
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" call "%~dp000_setup_env.bat"
call "%~dp0_env.bat"
if errorlevel 1 goto fail

if not exist "models\pretrained\yolo11s-pose.pt" goto fail_weights
if not exist "configs\train_config_pose_v2.yaml" goto fail

if exist "runtime\pause.flag" del /q "runtime\pause.flag"
if not exist "models\checkpoints_pose_v2" mkdir "models\checkpoints_pose_v2"

if exist "models\checkpoints_pose_v2\last.pt" (
    echo [RESUME] models\checkpoints_pose_v2\last.pt found.
) else (
    echo [START] Train gripper pose from models\pretrained\yolo11s-pose.pt.
)

"%PY%" "%ROOT%\scripts\train.py" --config "%ROOT%\configs\train_config_pose_v2.yaml" --data "E:\具身智能项目、\matrix_pharmacy\datasets\pose_gripper_v2\data.yaml" --model "%ROOT%\models\pretrained\yolo11s-pose.pt" --ckpt-dir "%ROOT%\models\checkpoints_pose_v2" --name pharmacy_pose_v2 %*
if errorlevel 1 goto fail

echo.
echo [DONE] best.pt / last.pt saved in models\checkpoints_pose_v2\
popd
pause
exit /b 0

:fail_weights
echo [FAILED] models\pretrained\yolo11s-pose.pt not found.
goto fail
:fail
echo.
echo [FAILED] See message above.
popd
pause
exit /b 1
