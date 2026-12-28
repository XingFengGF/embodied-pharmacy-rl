@echo off
pushd "%~dp0"

echo ============================================================
echo   Medicine YOLO - Setup local environment
echo   All dependencies stay inside this folder.
echo   Works from any drive letter or folder name.
echo ============================================================
echo.

rem ---- [1/4] local .venv: create if missing, repair if moved ----
if not exist ".venv\Scripts\python.exe" goto create_venv

echo [1/4] Checking .venv ...
call "%~dp0_env.bat"
if not errorlevel 1 goto paths

echo       .venv cannot start on this machine, rebuilding it ...
rmdir /s /q ".venv"

:create_venv
echo [1/4] Creating .venv ...
py -3.12 -c "import sys" >nul 2>nul
if not errorlevel 1 goto create_py312
python -c "import sys" >nul 2>nul
if not errorlevel 1 goto create_python
goto nopython

:create_py312
py -3.12 -m venv ".venv"
if errorlevel 1 goto fail
goto after_create

:create_python
python -m venv ".venv"
if errorlevel 1 goto fail

:after_create
call "%~dp0_env.bat"
if errorlevel 1 goto fail

rem ---- [2/4] make all stored paths point to THIS folder ----
:paths
echo [2/4] Fixing paths for this machine ...
"%PY%" "%ROOT%\pipeline\fix_paths.py"
if errorlevel 1 goto fail

rem ---- [3/4] dependencies ----
echo [3/4] Installing dependencies ...
dir /b "wheels\*.whl" >nul 2>nul
if errorlevel 1 goto pip_online
echo       Offline wheels found in wheels\ ...
"%PY%" -m pip install --no-index --find-links "wheels" -r "requirements.txt"
if not errorlevel 1 goto check
echo       Offline install failed, trying mirror ...

:pip_online
"%PY%" -m pip install -r "requirements.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple
if errorlevel 1 goto fail

:check
echo [4/4] Environment check ...
"%PY%" -c "import sys, torch, ultralytics, cv2, numpy; print('python', sys.version.split()[0]); print('torch', torch.__version__); print('cuda_compiled', torch.version.cuda); print('cuda_available', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print('ultralytics', ultralytics.__version__); print('opencv', cv2.__version__)"
if errorlevel 1 goto fail

echo.
echo [OK] Environment is inside .\.venv
echo      Copy the whole medicine_yolo folder to another PC/drive and run any bat there.
popd
pause
exit /b 0

:nopython
echo.
echo [ERROR] Python 3.12 not found and no usable .venv.
echo         Install Python 3.12 with "Add to PATH" checked, then run this bat again.
popd
pause
exit /b 1

:fail
echo.
echo [ERROR] Setup failed. Read the messages above.
popd
pause
exit /b 1
