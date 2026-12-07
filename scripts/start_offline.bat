@echo off
setlocal
cd /d "%~dp0.."

set APP_PROFILE=offline
set SCENE=ops
set OPS_COLLECTION_NAME=ops_kb
set LLM_BASE_URL=http://127.0.0.1:11434/v1
set LLM_MODEL=qwen2.5:7b
set DEEPSEEK_API_KEY=
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set RETRIEVAL_TOP_K=8
set PYTHONIOENCODING=utf-8

echo Starting offline profile: local LLM + local Chroma + synthetic ops KB
echo   Prerequisites:
echo     1. ollama serve
echo     2. ollama pull qwen2.5:7b
echo     3. python scripts\build_ops_kb.py --recreate
echo   URL: http://127.0.0.1:8000/
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
