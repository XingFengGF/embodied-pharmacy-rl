@echo off
rem ============================================================
rem  Medicine YOLO - shared environment bootstrap
rem  (ASCII only, safe under any console code page)
rem
rem  Usage from any .bat in this folder:  call "%~dp0_env.bat"
rem  Exports: ROOT = project folder, PY = local venv python.exe
rem  Returns errorlevel 1 when the local python cannot be started.
rem
rem  Why: .venv\pyvenv.cfg stores an absolute path to the bundled
rem  runtime. After moving the folder to another drive or PC that
rem  path is stale, so we rewrite it for the current location.
rem ============================================================

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
set "PY=%ROOT%\.venv\Scripts\python.exe"
set "BOOT_PY=%ROOT%\runtime\python312\python.exe"

call :venv_ok
if not errorlevel 1 goto :env_ok

echo [env] Repairing local python paths for this machine ...
if not exist "%BOOT_PY%" goto :heal_system
"%BOOT_PY%" "%ROOT%\pipeline\fix_paths.py"
goto :heal_check

:heal_system
py -3.12 -c "import sys" >nul 2>nul
if errorlevel 1 goto :heal_python
py -3.12 "%ROOT%\pipeline\fix_paths.py"
goto :heal_check

:heal_python
python -c "import sys" >nul 2>nul
if errorlevel 1 goto :env_bad
python "%ROOT%\pipeline\fix_paths.py"

:heal_check
call :venv_ok
if not errorlevel 1 goto :env_ok

:env_bad
echo [env] ERROR: local python in .venv cannot start.
echo        Need runtime\python312\python.exe or system Python 3.12.
echo        If .venv is damaged, delete the .venv folder and run 00_setup_env.bat.
exit /b 1

:env_ok
exit /b 0

:venv_ok
if not exist "%PY%" exit /b 1
"%PY%" -c "import sys" >nul 2>nul
if errorlevel 1 exit /b 1
exit /b 0
