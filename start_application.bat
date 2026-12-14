@echo off
cd /d "%~dp0"
start "CerviVision Backend" cmd /k call "backend\start_backend.bat"
start "CerviVision Frontend" cmd /k call "frontend\start_frontend.bat"
timeout /t 5 /nobreak >nul
start "" "http://127.0.0.1:5173"
