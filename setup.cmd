@echo off
setlocal
cd /d "%~dp0"

echo === Creating virtual environment (Python 3.11) ===
py -3.11 -m venv venv || python -m venv venv
if errorlevel 1 (echo Failed to create venv & exit /b 1)

call venv\Scripts\activate.bat

echo === Upgrading pip ===
python -m pip install --upgrade pip

echo === Installing PyTorch (CUDA 12.8 build for RTX 5070) ===
pip install torch --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 (echo Torch install failed & exit /b 1)

echo === Installing remaining dependencies ===
pip install -r requirements.txt
if errorlevel 1 (echo Dependency install failed & exit /b 1)

echo === Verifying environment ===
python scripts\check_env.py

echo.
echo Setup complete. Run start.cmd to launch the app.
endlocal
