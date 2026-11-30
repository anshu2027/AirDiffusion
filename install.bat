@echo off
setlocal
cd /d "%~dp0"
title airdiffusion installer
echo.
echo   airdiffusion installer - everything is installed into this folder and runs on this PC only.
echo.

rem ---------------------------------------------------------------- Python 3.10+
rem Prefer the versions every library ships Windows builds for (3.12, 3.11), then any 3.10+.
set "PY="
where py >nul 2>nul
if not errorlevel 1 (
  for %%v in (3.12 3.11 3.13 3.10 3) do (
    if not defined PY (
      py -%%v -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
      if not errorlevel 1 set "PY=py -%%v"
    )
  )
)
if not defined PY (
  where python >nul 2>nul
  if not errorlevel 1 (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul
    if not errorlevel 1 set "PY=python"
  )
)
if not defined PY (
  echo   Python 3.10 or newer was not found.
  echo   Install Python 3.12 ^(64-bit^) from https://www.python.org/downloads/  - tick "Add python.exe to PATH" -
  echo   then run install.bat again.
  echo.
  pause
  exit /b 1
)

rem ---------------------------------------------------------------- private environment
if not exist ".venv\Scripts\python.exe" (
  echo   creating a private Python environment in .venv ...
  %PY% -m venv .venv
  if errorlevel 1 (
    echo   could not create the environment.
    pause
    exit /b 1
  )
)
set "VPY=%~dp0.venv\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip wheel --quiet

rem ---------------------------------------------------------------- PyTorch for this GPU
set "TORCH_OK="
for /f "usebackq tokens=1,2" %%u in (`""%VPY%" install_helper.py torch-candidates"`) do (
  if not defined TORCH_OK (
    echo.
    echo   installing PyTorch for %%v from %%u ...
    "%VPY%" -m pip install --upgrade torch torchvision --index-url %%u
    if not errorlevel 1 (
      "%VPY%" install_helper.py check %%v
      if not errorlevel 1 set "TORCH_OK=%%v"
    )
  )
)
if not defined TORCH_OK (
  echo.
  echo   PyTorch could not be installed. Check your internet connection and run install.bat again.
  pause
  exit /b 1
)
if "%TORCH_OK%"=="cpu" (
  echo.
  echo   NOTE: no usable GPU was found ^(or its driver is too old^) - images will be generated on the CPU,
  echo   which works but is slow. NVIDIA users: update the driver from nvidia.com and run install.bat again.
)

rem ---------------------------------------------------------------- airdiffusion + model libraries
echo.
echo   installing airdiffusion and the model libraries ...
"%VPY%" -m pip install --upgrade ".[models]"
if errorlevel 1 (
  echo   installation failed - see the messages above.
  pause
  exit /b 1
)

echo.
"%VPY%" -m airdiffusion doctor
echo.
echo   Done. Start the app with  run-ui.bat  (it opens in your web browser).
echo   Before you use a model, read DISCLAIMER.md and the model's license, and follow them.
echo.
pause
