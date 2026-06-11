@echo off
chcp 65001 >nul
REM Khoi chay virtual environment va chay script lam sach dataset

set "SCRIPT_DIR=%~dp0"
set "PROJECT_DIR=%SCRIPT_DIR%.."
pushd "%PROJECT_DIR%"
if errorlevel 1 (
    echo [ERROR] Khong the chuyen vao thu muc project: %PROJECT_DIR%
    pause
    exit /b 1
)

echo ========================================
echo Vietnamese Sentiment Analysis Dataset Cleaning
echo ========================================
echo.

REM Kiem tra xem .venv da ton tai chua
if not exist .venv (
    echo [1/3] Tao virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Khong the tao virtual environment
        pause
        exit /b 1
    )
    echo [OK] Virtual environment da tao
) else (
    echo [OK] Virtual environment da ton tai
)

echo.
echo [2/3] Kich hoat virtual environment...
call .venv\Scripts\activate.bat
if errorlevel 1 (
    echo [ERROR] Khong the kich hoat virtual environment
    pause
    exit /b 1
)
echo [OK] Virtual environment da kich hoat

echo.
echo [3/3] Cai dat thu vien phu thuoc...
pip install -q -r "%SCRIPT_DIR%requirements.txt"
if errorlevel 1 (
    echo [ERROR] Khong the cai dat thu vien phu thuoc
    popd
    pause
    exit /b 1
)
echo [OK] Thu vien phu thuoc da cai dat

echo.
echo ========================================
echo Chay script lam sach dataset...
echo ========================================
echo.

python "%SCRIPT_DIR%clean_dataset.py"

echo.
echo ========================================
echo [OK] Hoan tat!
echo ========================================
echo.
echo Bao cao duoc luu tai:
echo - Du lieu sach: outputs\clean-dataset\
echo - Bao cao:      outputs\docs\
echo.
popd
pause
