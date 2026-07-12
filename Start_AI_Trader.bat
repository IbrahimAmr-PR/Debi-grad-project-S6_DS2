@echo off
color 0A
title AI Quant Trader - Live Dashboard

echo.
echo  ╔══════════════════════════════════════════════════╗
echo  ║        AI QUANT TRADER  -  LAUNCHING...          ║
echo  ╚══════════════════════════════════════════════════╝
echo.

:: 1. Start Backend
echo  [1/3] Starting AI Backend Engine (FastAPI :8000)...
start "AI Backend" cmd /c "python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"
timeout /t 4 /nobreak > nul

:: 2. Start Frontend
echo  [2/3] Starting Dashboard UI (React :5173)...
start "AI Dashboard" cmd /c "cd frontend && npm run dev"
timeout /t 3 /nobreak > nul

:: 3. Open Browser
echo  [3/3] Opening Live Dashboard in browser...
start http://localhost:5173

echo.
echo  ╔══════════════════════════════════════════════════╗
echo  ║   SYSTEM ONLINE - DO NOT CLOSE BLACK WINDOWS    ║
echo  ╚══════════════════════════════════════════════════╝
echo.
pause
