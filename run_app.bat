@echo off
title Student Performance Prediction App
echo =========================================================
echo    Student Performance AI Prediction Server
echo    FastAPI + Scikit-Learn Models + Interactive UI
echo    Auto-Mode Imputation for Empty Input Fields
echo =========================================================
echo.

REM Try Python 3.14 launcher first, then fallback to python
where py >nul 2>nul
if %errorlevel% equ 0 (
    echo Starting server with py -3.14...
    start http://127.0.0.1:8000
    py -3.14 -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
    goto end
)

if exist "C:\Python314\python.exe" (
    echo Starting server with C:\Python314\python.exe...
    start http://127.0.0.1:8000
    C:\Python314\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
    goto end
)

echo Starting server with system python...
start http://127.0.0.1:8000
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload

:end
pause
