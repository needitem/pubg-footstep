@echo off
setlocal
cd /d "%~dp0"
echo [1/3] Checking Python...
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if not errorlevel 1 goto venv
echo Python 3.10 or newer was not found.
choice /c YN /m "Install Python 3.12 from the official winget source now"
if errorlevel 2 goto manual
winget install --id Python.Python.3.12 -e --source winget
echo.
echo When Python has finished installing, close this window and run install.bat again.
pause
exit /b 1
:manual
echo Install Python 3.12 from https://www.python.org/downloads/ and run install.bat again.
pause
exit /b 1
:venv
echo [2/3] Installing packages into this folder...
if not exist ".venv\Scripts\python.exe" py -3 -m venv .venv
if not exist ".venv\Scripts\python.exe" goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo [3/3] Checking the filter...
".venv\Scripts\python.exe" -m footstep_eq.start --new --check
if errorlevel 1 goto fail
echo.
echo Done. Install VB-CABLE next, then use new_model.bat. See README_KO.txt.
pause
exit /b 0
:fail
echo.
echo Installation failed. Please copy the message above.
pause
exit /b 1
