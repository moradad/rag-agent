@echo off
setlocal

REM Start the API and, if available, a temporary public tunnel.
REM NOTE: keep this file ASCII-only (no Chinese).

cd /d "%~dp0"

start "rag-agent API" cmd /k "%~dp0start_api.bat"
timeout /t 3 >nul

echo.
echo API should be running at http://127.0.0.1:8000
echo.
echo Temporary public URL (no ICP filing needed, URL changes on restart):
echo   cloudflared tunnel --url http://127.0.0.1:8000
echo.

where cloudflared >nul 2>nul
if errorlevel 1 (
  echo [WARN] cloudflared not found.
  echo        Install with: winget install --id Cloudflare.cloudflared
  echo        Or download from https://github.com/cloudflare/cloudflared/releases
  echo.
  pause
  exit /b 0
)

echo Starting cloudflared ...
echo Copy the https URL printed below and open it on your phone.
echo Press Ctrl+C to stop the tunnel.
echo.

cloudflared tunnel --url http://127.0.0.1:8000

echo.
pause
