# -*- coding: utf-8 -*-
"""服务层配置：惰性读取环境变量。

铁律：导入本模块不得校验 Key、不得连库、不得抛错。
缺失配置只在实际调用时暴露，保证 ``import app.main`` 在无 Key 环境下也能通过。
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from urllib.parse import urlparse

from dotenv import load_dotenv

_env_loaded = False


class ConfigError(RuntimeError):
    """配置缺失（例如未设置 DEEPSEEK_API_KEY）。"""


@dataclass(frozen=True)
class Settings:
    deepseek_api_key: str | None
    llm_model: str
    llm_base_url: str
    collection_name: str
    api_host: str
    api_port: int
    retrieval_max_distance: float | None
    retrieval_mode: str
    retrieval_rrf_k: int
    retrieval_candidate_size: int
    retrieval_top_k: int
    rerank_enabled: bool
    rerank_model: str
    rerank_top_n: int
    query_rewrite_enabled: bool
    app_profile: str
    scene: str
    ops_collection_name: str
    pii_redaction_enabled: bool
    injection_guard_enabled: bool
    session_secret: str | None
    session_ttl_seconds: int
    session_strict: bool
    demo_rate_per_hour: int
    demo_rate_per_day: int
    daily_token_limit: int
    price_per_1k_tokens: float


def _load_env_once() -> None:
    """只加载一次 .env，且不覆盖已有环境变量。"""
    global _env_loaded
    if not _env_loaded:
        load_dotenv(override=False)
        _env_loaded = True


def _optional_float(value: str | None) -> float | None:
    """空值或非法值按"未配置"处理，保证导入与启动不因阈值报错。"""
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _int_env(name: str, default: int, minimum: int | None = None) -> int:
    """读取整数配置；空值或非法值回退默认值，保证导入无副作用。"""
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, value) if minimum is not None else value


def _flag_env(name: str, default: bool = False) -> bool:
    """读取布尔开关，默认关闭。"""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _choice_env(name: str, default: str, choices: set[str]) -> str:
    """读取枚举配置，非法值回退默认，避免启动失败。"""
    value = (os.getenv(name) or default).strip().lower()
    return value if value in choices else default


def collection_for_scene(settings: "Settings", scene: str | None = None) -> str:
    """按场景选择 collection；默认场景保持原有 collection 不变。"""
    resolved = (scene or settings.scene).strip().lower()
    return settings.ops_collection_name if resolved == "ops" else settings.collection_name


def get_settings() -> Settings:
    _load_env_once()
    return Settings(
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY"),
        llm_model=os.getenv("LLM_MODEL", "deepseek-chat"),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1"),
        collection_name=os.getenv("COLLECTION_NAME", "rag_demo"),
        api_host=os.getenv("API_HOST", "127.0.0.1"),
        api_port=int(os.getenv("API_PORT", "8000")),
        retrieval_max_distance=_optional_float(os.getenv("RETRIEVAL_MAX_DISTANCE")),
        retrieval_mode=(os.getenv("RETRIEVAL_MODE") or "vector").strip().lower(),
        retrieval_rrf_k=_int_env("RETRIEVAL_RRF_K", 60, minimum=1),
        retrieval_candidate_size=_int_env("RETRIEVAL_CANDIDATE_SIZE", 50, minimum=1),
        retrieval_top_k=_int_env("RETRIEVAL_TOP_K", 5, minimum=1),
        rerank_enabled=_flag_env("RERANK_ENABLED"),
        rerank_model=os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base"),
        rerank_top_n=_int_env("RERANK_TOP_N", 50, minimum=1),
        query_rewrite_enabled=_flag_env("QUERY_REWRITE_ENABLED"),
        app_profile=_choice_env("APP_PROFILE", "demo", {"demo", "offline"}),
        scene=_choice_env("SCENE", "fastapi", {"fastapi", "ops"}),
        ops_collection_name=os.getenv("OPS_COLLECTION_NAME", "ops_kb"),
        pii_redaction_enabled=_flag_env("PII_REDACTION_ENABLED", True),
        injection_guard_enabled=_flag_env("INJECTION_GUARD_ENABLED", True),
        session_secret=os.getenv("SESSION_SECRET"),
        session_ttl_seconds=int(os.getenv("SESSION_TTL_SECONDS", "86400")),
        session_strict=os.getenv("SESSION_STRICT", "0").lower() in {"1", "true", "yes", "on"},
        demo_rate_per_hour=int(os.getenv("DEMO_RATE_PER_HOUR", "20")),
        demo_rate_per_day=int(os.getenv("DEMO_RATE_PER_DAY", "200")),
        daily_token_limit=int(os.getenv("DAILY_TOKEN_LIMIT", "200000")),
        price_per_1k_tokens=float(os.getenv("PRICE_PER_1K_TOKENS", "0.002")),
    )


def require_api_key(settings: Settings | None = None) -> str:
    """真正要调用 LLM 时才校验 Key。"""
    current = settings or get_settings()
    if not current.deepseek_api_key:
        raise ConfigError("未配置 DEEPSEEK_API_KEY，请在 .env 或环境变量中设置")
    return current.deepseek_api_key


def resolve_api_key(settings: Settings | None = None) -> str:
    """云端要求真实 Key；本地 OpenAI 兼容端点允许占位 Key。"""
    current = settings or get_settings()
    if current.deepseek_api_key:
        return current.deepseek_api_key
    host = urlparse(current.llm_base_url).hostname or ""
    if host in {"127.0.0.1", "localhost", "::1"}:
        return "not-needed"
    raise ConfigError("未配置 DEEPSEEK_API_KEY，请在 .env 或环境变量中设置")
