@echo off
setlocal

REM Start the multi-tool ReAct Agent ONLY (no DB rebuilding).
REM If you changed documents in Data_base, run build_db.bat once first.
REM NOTE: keep this file ASCII-only (no Chinese). cmd.exe parses .bat using the
REM system ANSI codepage, so non-ASCII text gets garbled and breaks parsing.

set "PY=E:\Tools\Python\python.exe"
if not exist "%PY%" set "PY=python"

cd /d "%~dp0"

if not exist "chroma_pure_db\chroma.sqlite3" (
  echo [WARN] Vector DB not found.
  echo        Run build_db.bat first to ingest documents from Data_base.
  echo.
)

echo Starting multi-tool Agent ...
echo   Open in browser: http://127.0.0.1:7862
echo   Press Ctrl+C to stop.
echo.
"%PY%" agent_react.py

echo.
pause
