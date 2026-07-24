@echo off
title Sales Forecasting Platform - Startup
color 0A

echo =======================================================
echo   Starting Sales Forecasting System (DEPI Project)
echo =======================================================
echo.

:: إجبار الشاشة إنها تفتح جوه فولدر المشروع الحالي
cd /d "%~dp0"

echo [1] Launching Backend (FastAPI Server)...
start "FastAPI Backend" cmd /k "python -m uvicorn main:app --reload"

:: انتظار 4 ثواني عشان السيرفر يقوم
timeout /t 4 /nobreak > NUL

echo [2] Launching Frontend (Streamlit Dashboard)...
start "Streamlit Dashboard" cmd /k "python -m streamlit run master_dashboard.py"

echo.
echo ✅ All services are up and running!
echo You can minimize this window.
pause