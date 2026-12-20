@echo off
setlocal
cd /d "%~dp0"
if /i "%~1"=="--help" goto usage
if not exist ".venv\Scripts\python.exe" (
    echo Python environment not found. Run the Setup steps in README.md first.
    if "%~1"=="" pause
    exit /b 1
)
if /i "%~1"=="live" goto live
if /i "%~1"=="demo" goto demo
if /i "%~1"=="report" goto report
if not "%~1"=="" goto usage

echo Sign Language Recognition
echo.
echo   1. Live webcam
echo   2. Recorded demo
echo   3. Replay report
echo   Q. Quit
echo.
choice /c 123Q /n /m "Choose a mode: "
if errorlevel 4 exit /b 0
if errorlevel 3 goto report
if errorlevel 2 goto demo

:live
set "target=src.prediction"
goto run

:demo
set "target=src.prediction --demo"
goto run

:report
set "target=src.evaluate"

:run
echo Loading the sign recognition model...
".venv\Scripts\python.exe" -u -m %target%
set "status=%errorlevel%"
if "%~1"=="" pause
exit /b %status%

:usage
echo Usage: run.cmd [live ^| demo ^| report]
if /i "%~1"=="--help" exit /b 0
exit /b 2