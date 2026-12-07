# -*- coding: utf-8 -*-
"""演示环境的限流与用量估算（进程内，重启清零）。

为什么不用 Redis：
  - 演示环境只有一个进程，进程内计数足够；
  - 真正的硬闸是「每日 token 上限」，IP 限流只防误用；
  - 生产多副本时应换 Redis，届时保持同样的函数契约即可。

token 估算说明：按字符数 / 2 粗略折算，仅用于预算控制，不承诺与账单一致。
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from datetime import date
from typing import Any, Deque

from app.core.config import get_settings

_lock = threading.Lock()
_hits: dict[str, Deque[float]] = defaultdict(deque)
_day = date.today().isoformat()
_requests_today = 0
_tokens_today = 0
_started = time.time()

WINDOW_SECONDS = 3600


class DemoLimitError(RuntimeError):
    """超出演示额度。retry_after 用于响应头 Retry-After。"""

    def __init__(self, message: str, retry_after: int = 60):
        super().__init__(message)
        self.retry_after = max(1, int(retry_after))


def estimate_tokens(chars: int) -> int:
    return max(1, (max(0, chars) + 1) // 2)


def _rollover() -> None:
    """跨日清零（调用方需持锁）。"""
    global _day, _requests_today, _tokens_today
    today = date.today().isoformat()
    if today != _day:
        _day = today
        _requests_today = 0
        _tokens_today = 0


def client_key(request: Any) -> str:
    """优先取隧道/代理写入的真实 IP，其次 X-Forwarded-For，最后直连地址。"""
    headers = request.headers
    forwarded = headers.get("cf-connecting-ip") or headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return getattr(request.client, "host", None) or "unknown"


def check_and_reserve(ip: str, prompt_chars: int) -> None:
    """校验并预占一次请求；超限抛 DemoLimitError。"""
    settings = get_settings()
    now = time.time()
    global _requests_today, _tokens_today
    with _lock:
        _rollover()
        queue = _hits[ip]
        while queue and now - queue[0] > WINDOW_SECONDS:
            queue.popleft()

        if len(queue) >= settings.demo_rate_per_hour:
            wait = int(WINDOW_SECONDS - (now - queue[0])) + 1
            raise DemoLimitError(f"请求太频繁，请 {wait} 秒后再试", retry_after=wait)

        if _requests_today >= settings.demo_rate_per_day:
            raise DemoLimitError("今日演示请求数已用完，请明天再来", retry_after=3600)

        estimated = estimate_tokens(prompt_chars)
        if _tokens_today + estimated > settings.daily_token_limit:
            raise DemoLimitError("今日演示额度已用完，请明天再来", retry_after=3600)

        queue.append(now)
        _requests_today += 1
        _tokens_today += estimated


def record_usage(ip: str, prompt_chars: int, answer_chars: int) -> None:
    """记录回答部分（prompt 已在 check_and_reserve 预占）。"""
    _ = ip
    extra = estimate_tokens(answer_chars)
    global _tokens_today
    with _lock:
        _rollover()
        _tokens_today += extra


def snapshot() -> dict[str, Any]:
    settings = get_settings()
    with _lock:
        _rollover()
        # 清理已过期且没有新请求的 IP，避免 unique_ips 虚高
        for key in [k for k, v in _hits.items() if not v]:
            _hits.pop(key, None)
        tokens = _tokens_today
        return {
            "date": _day,
            "requests_today": _requests_today,
            "tokens_today_estimated": tokens,
            "cost_today_estimated": round(tokens / 1000 * settings.price_per_1k_tokens, 4),
            "unique_ips": len(_hits),
            "uptime_seconds": int(time.time() - _started),
            "limits": {
                "per_hour": settings.demo_rate_per_hour,
                "per_day": settings.demo_rate_per_day,
                "daily_tokens": settings.daily_token_limit,
                "price_per_1k_tokens": settings.price_per_1k_tokens,
            },
        }


def reset() -> None:
    """仅测试使用：清空计数。"""
    global _day, _requests_today, _tokens_today, _started
    with _lock:
        _hits.clear()
        _day = date.today().isoformat()
        _requests_today = 0
        _tokens_today = 0
        _started = time.time()
