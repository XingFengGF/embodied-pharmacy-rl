@echo off
pushd "%~dp0"

echo ============================================================
echo   Medicine Seg (outline) + Gripper Pose (skeleton) live camera
echo   Models: models\checkpoints_seg_v3b\best.pt
echo           models\checkpoints_pose_v3\best.pt
echo   Classes: bottle / box / cabinet outlines + gripper keypoints
echo ============================================================

if not exist ".venv\Scripts\python.exe" call "%~dp000_setup_env.bat"
call "%~dp0_env.bat"
if errorlevel 1 goto fail

if not exist "models\checkpoints_seg_v3b\best.pt" goto fail_seg
if not exist "models\checkpoints_pose_v3\best.pt" goto fail_pose

echo.
rem -- If --camera is already passed, skip the menu --
echo %* | findstr /i /c:"--camera" >nul
if not errorlevel 1 goto run_with_args

echo Scanning available cameras...
"%PY%" "%ROOT%\inference\live_camera.py" --list-cameras
echo.
set "CAMIDX="
set /p "CAMIDX=Select camera index (Enter=1 for RGB camera): "
if not defined CAMIDX set "CAMIDX=1"
set "CAMARGS=--camera %CAMIDX% %*"
goto run

:run_with_args
set "CAMARGS=%*"

:run
echo.
echo Controls: q/ESC quit / p pause / s save frame + JSON
echo.
"%PY%" "%ROOT%\inference\live_seg_pose.py" --seg-weights "%ROOT%\models\checkpoints_seg_v3b\best.pt" --pose-weights "%ROOT%\models\checkpoints_pose_v3\best.pt" --save-dir "%ROOT%\results\predictions\live_seg_pose" %CAMARGS%
if errorlevel 1 goto fail

echo.
echo Camera closed.
popd
pause
exit /b 0

:fail_seg
echo [FAILED] models\checkpoints_seg_v3b\best.pt not found.
goto fail
:fail_pose
echo [FAILED] models\checkpoints_pose_v3\best.pt not found.
goto fail
:fail
echo.
echo [FAILED] See message above.
popd
pause
exit /b 1
