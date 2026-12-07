@echo off
setlocal

REM Start the FastAPI service ONLY (HTTP + SSE). No DB rebuilding.
REM NOTE: keep this file ASCII-only (no Chinese). cmd.exe parses .bat using the
REM system ANSI codepage, so non-ASCII text gets garbled and breaks parsing.

set "PY=E:\Tools\Python\python.exe"
if not exist "%PY%" set "PY=python"

cd /d "%~dp0"

if "%COLLECTION_NAME%"=="" set "COLLECTION_NAME=fastapi_zh"
if "%API_PORT%"=="" set "API_PORT=8000"
set "PYTHONIOENCODING=utf-8"

if not exist "chroma_pure_db\chroma.sqlite3" (
  echo [WARN] Vector DB not found.
  echo        Run build_db.bat first to ingest documents from Data_base.
  echo.
)

echo Starting rag-agent API ...
echo   Collection : %COLLECTION_NAME%
echo   Endpoint   : http://127.0.0.1:%API_PORT%
echo   Swagger    : http://127.0.0.1:%API_PORT%/docs
echo   Press Ctrl+C to stop.
echo.

"%PY%" -m uvicorn app.main:app --host 127.0.0.1 --port %API_PORT%

echo.
pause
