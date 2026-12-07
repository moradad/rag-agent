# -*- coding: utf-8 -*-
"""检索层的最小数据契约。

检索模块只返回标准化片段，不负责拼回答文本，也不依赖 Agent 提示词。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from app.retrieval.filters import FilterSet


@dataclass(frozen=True)
class RetrievalResult:
    text: str
    source_path: str
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class Retriever(Protocol):
    def retrieve(
        self,
        query: str,
        top_k: int,
        filters: FilterSet | None = None,
    ) -> list[RetrievalResult]: ...


def result_from_pair(
    text: str | None,
    metadata: dict[str, Any] | None,
    score: float = 0.0,
) -> RetrievalResult:
    """把 Chroma 的 (document, metadata) 转成统一结果，保留 source_path。"""
    meta = dict(metadata or {})
    source = meta.get("source_path") or meta.get("source") or "未知来源"
    return RetrievalResult(
        text=text or "",
        source_path=str(source),
        score=float(score),
        metadata=meta,
    )
