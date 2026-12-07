@echo off
setlocal
cd /d "%~dp0.."

set APP_PROFILE=demo
set SCENE=ops
set COLLECTION_NAME=fastapi_zh
set OPS_COLLECTION_NAME=ops_kb
set RETRIEVAL_TOP_K=8
set PYTHONIOENCODING=utf-8

echo Starting demo profile: FastAPI API + synthetic ops KB
echo   URL: http://127.0.0.1:8000/
echo   Docs: http://127.0.0.1:8000/docs
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
