# -*- coding: utf-8 -*-
"""共享配置：embedding 模型选择 + ChromaDB 连接

所有读写向量库的脚本都必须使用【同一个】embedding 模型，
否则查询向量与库内向量的维度/语义空间不一致，检索结果会完全错乱。
本模块统一收口这层配置，避免各脚本重复且不一致地声明。

模型选择策略：
  1. 优先使用本地已下载的模型目录（离线可用，无需联网）
  2. 若本地不存在，则回退到 HuggingFace 模型名（首次运行会自动下载）
     国内网络建议配合镜像：HF_ENDPOINT=https://hf-mirror.com

【模型演进说明】
  初版使用 all-MiniLM-L6-v2（英文模型），评测显示对中文语料的语义检索
  效果甚至低于随机检索 baseline；改用 BAAI/bge-small-zh-v1.5（中文语义
  模型）后检索指标显著提升，详见 README「评测驱动优化」小节。
"""

import os
import threading

# ---------- 本地模型目录（离线优先） ----------
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_MODEL_DIR = os.path.join(_BASE_DIR, "models", "bge-small-zh-v1.5")
FALLBACK_MODEL_NAME = "BAAI/bge-small-zh-v1.5"

if os.path.isdir(LOCAL_MODEL_DIR):
    EMBEDDING_MODEL = LOCAL_MODEL_DIR
    # 本地已有模型 -> 完全离线，避免 huggingface_hub 联网校验导致的超时重试
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
else:
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", FALLBACK_MODEL_NAME)
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# ---------- 向量库 ----------
CHROMA_PATH = os.getenv("CHROMA_PATH", os.path.join(_BASE_DIR, "chroma_pure_db"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rag_demo")

_embedding_fn = None
_embedding_lock = threading.Lock()

_client = None
_client_lock = threading.Lock()


def get_embedding_function():
    """惰性构造 embedding function（首次调用会加载模型，约 10s）。

    加锁避免后台预热与首个请求并发时重复加载（10s 的重复开销不可接受）。
    """
    global _embedding_fn
    if _embedding_fn is None:
        with _embedding_lock:
            if _embedding_fn is None:
                from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

                _embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
    return _embedding_fn


def get_client():
    """复用同一个 Chroma 客户端（新建一次约 1.9s，健康检查也会用到）。"""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                import chromadb

                _client = chromadb.PersistentClient(path=CHROMA_PATH)
    return _client


def get_collection(name: str | None = None):
    """获取已存在的集合（不存在则抛错，提示先建库）。

    name 为空时使用环境变量 COLLECTION_NAME，保持原有调用完全等价。
    """
    return get_client().get_collection(
        name or COLLECTION_NAME, embedding_function=get_embedding_function()
    )


def get_or_create_collection(name: str | None = None):
    target = name or COLLECTION_NAME
    client = get_client()
    if target in [c.name for c in client.list_collections()]:
        return client.get_collection(target, embedding_function=get_embedding_function())
    return client.create_collection(target, embedding_function=get_embedding_function())
