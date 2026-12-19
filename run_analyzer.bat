@echo off
chcp 65001 >nul
cd /d "%~dp0"
if "%~1"=="" (
    start "" pythonw main.py
    if errorlevel 1 python main.py
) else (
    start "" pythonw main.py "%~1"
    if errorlevel 1 python main.py "%~1"
)
