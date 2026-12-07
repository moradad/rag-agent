# -*- coding: utf-8 -*-
"""服务端签发会话：无状态 HMAC 令牌，客户端不可猜、不可串。

令牌格式：``sid.iat.sig``
  - sid：secrets.token_urlsafe(12)，即 MemorySaver 的 thread_id；
  - iat：秒级时间戳，用于 TTL；
  - sig：HMAC-SHA256(SESSION_SECRET, "sid.iat") 的前 32 位十六进制。

设计取舍：
  - 不引入数据库/JWT 库，标准库足够；
  - 未配置 SESSION_SECRET 时进程启动生成随机密钥，重启后旧会话失效，
    与 MemorySaver（进程内）行为一致；
  - 需要跨重启保留会话时，在 .env 里设置固定的 SESSION_SECRET。
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
import time

from app.core.config import get_settings

SESSION_COOKIE = "rag_session"
_secret_cache: str | None = None


class InvalidSessionError(RuntimeError):
    """显式传入的会话令牌无效或已过期。"""


def _secret() -> str:
    global _secret_cache
    configured = get_settings().session_secret
    if configured:
        return configured
    if _secret_cache is None:
        _secret_cache = secrets.token_hex(32)
    return _secret_cache


def session_ttl_seconds() -> int:
    return max(60, get_settings().session_ttl_seconds)


def _sign(sid: str, iat: int) -> str:
    message = f"{sid}.{iat}".encode("utf-8")
    return hmac.new(_secret().encode("utf-8"), message, hashlib.sha256).hexdigest()[:32]


def issue_session() -> str:
    """签发新会话令牌。"""
    sid = secrets.token_urlsafe(12)
    iat = int(time.time())
    return f"{sid}.{iat}.{_sign(sid, iat)}"


def verify_session(token: str | None) -> str | None:
    """校验令牌，成功返回 sid，失败返回 None。"""
    if not token:
        return None
    parts = token.split(".")
    if len(parts) != 3:
        return None
    sid, iat_text, signature = parts
    if not sid or not signature:
        return None
    try:
        iat = int(iat_text)
    except ValueError:
        return None
    if time.time() - iat > session_ttl_seconds():
        return None
    if not hmac.compare_digest(signature, _sign(sid, iat)):
        return None
    return sid
