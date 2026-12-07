@echo off
setlocal

REM Start both the API service (8000) and the Gradio demo (7862).
REM NOTE: keep this file ASCII-only (no Chinese).

cd /d "%~dp0"

echo Opening two windows: API (8000) and Gradio demo (7862) ...
start "rag-agent API" cmd /k "%~dp0start_api.bat"
timeout /t 2 >nul
start "rag-agent Gradio" cmd /k "%~dp0start_agent.bat"

echo.
echo Done. Close each window (or press Ctrl+C) to stop that service.
pause
