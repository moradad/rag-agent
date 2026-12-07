# -*- coding: utf-8 -*-
"""PII 脱敏：只替换识别出的模式，不改写普通文本。"""
from __future__ import annotations

import re
from typing import Any

PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("ID_CARD", re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")),
    ("PHONE", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")),
    ("IP", re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)")),
    ("API_KEY", re.compile(r"(?:sk-[A-Za-z0-9_-]{16,}|(?:api[_-]?key|token)\s*[:=]\s*[A-Za-z0-9_-]{16,})", re.IGNORECASE)),
)


def redact_text(text: str | None) -> tuple[str, int]:
    """返回脱敏文本与替换次数。"""
    if not text:
        return "", 0
    result = text
    total = 0
    for label, pattern in PATTERNS:
        result, count = pattern.subn(f"[{label}_REDACTED]", result)
        total += count
    return result, total


def redact_mapping(data: dict[str, Any] | None) -> dict[str, Any]:
    """对日志/反馈字典中的常见文本字段做脱敏。"""
    if not data:
        return {}
    fields = ("question", "answer", "reason", "description", "resolution", "message", "text")
    redacted = dict(data)
    for field in fields:
        value = redacted.get(field)
        if isinstance(value, str):
            safe, count = redact_text(value)
            redacted[field] = safe
            if count:
                redacted["redacted_fields"] = redacted.get("redacted_fields", []) + [field]
    return redacted
