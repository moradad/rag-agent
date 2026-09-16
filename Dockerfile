# ---------- RAG Agent 服务镜像 ----------
FROM python:3.11-slim

# Python 运行时优化：实时输出日志、不写 .pyc
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_ENDPOINT=https://hf-mirror.com \
    HF_HUB_DISABLE_XET=1

WORKDIR /app

# 系统依赖：sentence-transformers / chromadb 相关编译工具与健康检查用的 curl
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl \
    && rm -rf /var/lib/apt/lists/*

# 依赖单独一层，requirements 不变时命中镜像缓存，避免重复安装
COPY requirements.txt .
RUN pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

# 业务代码
COPY . .

# 构建期预下载 embedding 模型：运行时无需联网，且模型随镜像分发保证环境一致
RUN python -c "from huggingface_hub import snapshot_download; \
    snapshot_download('BAAI/bge-small-zh-v1.5', local_dir='./models/bge-small-zh-v1.5')"

# 默认以多工具 Agent 作为服务入口；数据看板通过 compose 覆盖 command 复用同一镜像
ENV AGENT_PORT=7862
EXPOSE 7862

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:7862/ || exit 1

CMD ["python", "agent_react.py"]
