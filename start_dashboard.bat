@echo off
setlocal

REM One-click launcher: start the data-flywheel dashboard.
REM NOTE: keep this file ASCII-only (no Chinese). cmd.exe parses .bat using the
REM system ANSI codepage, so non-ASCII text gets garbled and breaks parsing.

set "PY=E:\Tools\Python\python.exe"
if not exist "%PY%" set "PY=python"

cd /d "%~dp0"

echo Starting dashboard ...
echo   Open in browser: http://127.0.0.1:7861
echo   Press Ctrl+C to stop.
echo.
"%PY%" dashboard.py

echo.
pause
