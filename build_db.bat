@echo off
setlocal

REM Build / refresh the vector DB from documents in Data_base.
REM Run this ONLY on first setup, or after you add / change documents.
REM NOTE: this DELETES the existing collection and re-ingests everything.
REM NOTE: keep this file ASCII-only (no Chinese). cmd.exe parses .bat using the
REM system ANSI codepage, so non-ASCII text gets garbled and breaks parsing.

set "PY=E:\Tools\Python\python.exe"
if not exist "%PY%" set "PY=python"

cd /d "%~dp0"

echo Building / refreshing vector DB from Data_base ...
echo.
"%PY%" retriever_pure.py

echo.
echo Done. Now run start_agent.bat to launch the agent.
pause
