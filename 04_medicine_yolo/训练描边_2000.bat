@echo off
pushd "%~dp0"

echo ============================================================
echo   Segmentation (outline) training: bottle / box / cabinet
echo   Dataset: E:\...\matrix_pharmacy\datasets\seg_4class_v2
echo   Base: models\pretrained\yolo11s-seg.pt
echo   Output: models\checkpoints_seg_v2
echo ============================================================
echo.

if not exist ".venv\Scripts\python.exe" call "%~dp000_setup_env.bat"
call "%~dp0_env.bat"
if errorlevel 1 goto fail

if not exist "models\pretrained\yolo11s-seg.pt" goto fail_weights
if not exist "configs\train_config_seg_v2.yaml" goto fail

if exist "runtime\pause.flag" del /q "runtime\pause.flag"
if not exist "models\checkpoints_seg_v2" mkdir "models\checkpoints_seg_v2"

if exist "models\checkpoints_seg_v2\last.pt" (
    echo [RESUME] models\checkpoints_seg_v2\last.pt found.
) else (
    echo [START] Train segmentation from models\pretrained\yolo11s-seg.pt.
)

"%PY%" "%ROOT%\scripts\train.py" --config "%ROOT%\configs\train_config_seg_v2.yaml" --data "E:\具身智能项目、\matrix_pharmacy\datasets\seg_4class_v2\data.yaml" --model "%ROOT%\models\pretrained\yolo11s-seg.pt" --ckpt-dir "%ROOT%\models\checkpoints_seg_v2" --name pharmacy_seg_v2 %*
if errorlevel 1 goto fail

echo.
echo [DONE] best.pt / last.pt saved in models\checkpoints_seg_v2\
popd
pause
exit /b 0

:fail_weights
echo [FAILED] models\pretrained\yolo11s-seg.pt not found.
goto fail
:fail
echo.
echo [FAILED] See message above.
popd
pause
exit /b 1
