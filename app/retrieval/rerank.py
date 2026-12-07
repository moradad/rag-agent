# -*- coding: utf-8 -*-
"""可选 CrossEncoder 重排；模型不可用时自动降级。"""
from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, Protocol

from app.retrieval.base import RetrievalResult
from app.retrieval.filters import FilterSet

logger = logging.getLogger("app.retrieval.rerank")


class Reranker(Protocol):
    def rerank(self, query: str, results: list[RetrievalResult], top_k: int) -> list[RetrievalResult]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base", max_length: int = 512):
        self.model_name = model_name
        self.max_length = max_length
        self._model: Any = None
        self._failed = False

    def _load(self) -> Any:
        if self._model is None:
            if self._failed:
                raise RuntimeError(f"rerank 模型加载已失败：{self.model_name}")
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, max_length=self.max_length)
        return self._model

    def rerank(self, query: str, results: list[RetrievalResult], top_k: int) -> list[RetrievalResult]:
        if not results:
            return []
        if self._failed:
            return results[:top_k]
        try:
            model = self._load()
            scores = model.predict([(query, result.text) for result in results])
            scored: list[RetrievalResult] = []
            for result, raw_score in zip(results, scores):
                score = float(raw_score)
                meta = dict(result.metadata)
                meta["rerank_score"] = score
                scored.append(replace(result, score=score, metadata=meta))
            scored.sort(key=lambda item: item.score, reverse=True)
            return scored[:top_k]
        except Exception as exc:  # noqa: BLE001 - 重排失败不能打断问答
            self._failed = True
            logger.warning("rerank 不可用，后续查询固定降级为原始排序：%s", exc)
            return results[:top_k]


class RerankRetriever:
    """包装任意检索器，在候选集上做重排。"""

    def __init__(self, delegate: Any, reranker: Reranker | None = None, top_n: int = 50):
        self.delegate = delegate
        self.reranker = reranker or CrossEncoderReranker()
        self.top_n = max(1, int(top_n))

    def retrieve(
        self,
        query: str,
        top_k: int,
        filters: FilterSet | None = None,
    ) -> list[RetrievalResult]:
        if filters is None:
            candidates = self.delegate.retrieve(query, max(top_k, self.top_n))
        else:
            candidates = self.delegate.retrieve(query, max(top_k, self.top_n), filters=filters)
        return self.reranker.rerank(query, candidates, top_k)
