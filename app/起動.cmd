@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Please follow README.md to install Python and dependencies.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m mahjong_helper %*
if errorlevel 1 pause
