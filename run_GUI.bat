@echo off
setlocal
cd /d "%~dp0"

set "GUI_VENV=.venv_gui"

if not exist "%GUI_VENV%\Scripts\python.exe" (
    echo Creating GUI virtual environment...

    py -3.11 -m venv "%GUI_VENV%" 2>nul
    if errorlevel 1 (
        py -3.12 -m venv "%GUI_VENV%" 2>nul
    )

    if not exist "%GUI_VENV%\Scripts\python.exe" (
        echo.
        echo Could not create GUI venv with Python 3.11 or 3.12.
        echo Please install Python 3.11 or 3.12, then run this file again.
        echo Current project venv uses Python 3.14, which is not suitable for TensorFlow.
        echo.
        pause
        exit /b 1
    )
)

"%GUI_VENV%\Scripts\python.exe" -c "import tensorflow" 2>nul
if errorlevel 1 (
    echo Installing GUI requirements...
    "%GUI_VENV%\Scripts\python.exe" -m pip install --upgrade pip
    "%GUI_VENV%\Scripts\python.exe" -m pip install -r requirements_gui.txt
)

"%GUI_VENV%\Scripts\python.exe" sentiment_gui.py

pause
