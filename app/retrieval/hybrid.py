# -*- coding: utf-8 -*-
"""BM25 + 向量召回的 RRF 混合检索。

设计取舍：
  - 向量距离与 BM25 分数量纲不同，因此用 RRF 只融合排名；
  - BM25 索引按 collection 缓存，避免每次请求重建；
  - `rank_bm25` / `jieba` 可选，缺失时自动使用内置降级实现。
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Any, Iterable

from app.retrieval.base import RetrievalResult, result_from_pair
from app.retrieval.filters import FilterSet
from app.retrieval.vector import VectorRetriever

logger = logging.getLogger("app.retrieval.hybrid")

_TOKEN_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*|[\u4e00-\u9fff]+")
_BM25_CACHE: dict[tuple[Any, Any, int], "BM25Index"] = {}

try:
    import jieba  # type: ignore
except Exception:  # pragma: no cover - 环境可能未安装，走内置分词
    jieba = None

try:
    from rank_bm25 import BM25Okapi  # type: ignore
except Exception:  # pragma: no cover - 环境可能未安装，走内置实现
    BM25Okapi = None


def tokenize(text: str | None) -> list[str]:
    """中英混合分词：标识符保留，中文优先 jieba，缺失时字符二元组兜底。"""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer((text or "").lower()):
        chunk = match.group(0)
        if "\u4e00" <= chunk[0] <= "\u9fff":
            if jieba is not None:
                tokens.extend(part for part in jieba.lcut_for_search(chunk) if part.strip())
            else:
                tokens.append(chunk)
                tokens.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
        else:
            tokens.append(chunk)
    return tokens


class _FallbackBM25:
    """rank_bm25 缺失时的轻量 BM25 实现，保证功能可运行。"""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_lengths = [len(doc) for doc in corpus]
        self.avgdl = sum(self.doc_lengths) / len(corpus) if corpus else 0.0
        self.term_freqs = [Counter(doc) for doc in corpus]
        total = len(corpus)
        df: Counter[str] = Counter()
        for doc in corpus:
            df.update(set(doc))
        self.idf = {
            term: math.log(1.0 + (total - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def get_scores(self, query: list[str]) -> list[float]:
        query_counts = Counter(query)
        scores: list[float] = []
        for index, term_freq in enumerate(self.term_freqs):
            score = 0.0
            length = self.doc_lengths[index]
            denominator_base = 1.0 - self.b + self.b * length / self.avgdl if self.avgdl else 1.0
            for term, query_count in query_counts.items():
                freq = term_freq.get(term, 0)
                if not freq:
                    continue
                idf = self.idf.get(term, 0.0)
                score += idf * query_count * (freq * (self.k1 + 1.0)) / (freq + self.k1 * denominator_base)
            scores.append(score)
        return scores


class BM25Index:
    def __init__(self, documents: list[str], metadatas: list[dict[str, Any] | None]):
        self.documents = documents
        self.metadatas = metadatas
        corpus = [tokenize(doc) for doc in documents]
        if BM25Okapi is not None and corpus:
            self.model: Any = BM25Okapi(corpus)
        else:
            self.model = _FallbackBM25(corpus)

    def retrieve(
        self,
        query: str,
        top_k: int,
        filters: FilterSet | None = None,
    ) -> list[RetrievalResult]:
        if not self.documents:
            return []
        allowed = [
            index
            for index, meta in enumerate(self.metadatas)
            if filters is None or filters.empty or filters.matches(meta)
        ]
        if not allowed:
            return []
        scores = self.model.get_scores(tokenize(query))
        ranked = [
            index
            for index in sorted(allowed, key=lambda item: float(scores[item]), reverse=True)
            if float(scores[index]) > 0.0
        ]
        results: list[RetrievalResult] = []
        for rank, index in enumerate(ranked[:top_k], start=1):
            score = float(scores[index])
            meta = dict(self.metadatas[index] or {}) if index < len(self.metadatas) else {}
            meta["bm25_score"] = score
            results.append(result_from_pair(self.documents[index], meta, score))
        return results


class HybridRetriever:
    def __init__(
        self,
        collection: Any,
        rrf_k: int = 60,
        candidate_size: int = 50,
        vector_retriever: VectorRetriever | None = None,
    ):
        self.collection = collection
        self.rrf_k = max(1, int(rrf_k))
        self.candidate_size = max(1, int(candidate_size))
        self.vector = vector_retriever or VectorRetriever(collection)

    @staticmethod
    def _signature(collection: Any) -> tuple[Any, Any, int]:
        try:
            count = int(collection.count())
        except Exception:
            count = 0
        return (id(collection), getattr(collection, "name", None), count)

    def _index(self) -> BM25Index:
        signature = self._signature(self.collection)
        index = _BM25_CACHE.get(signature)
        if index is not None:
            return index
        payload = self.collection.get(include=["documents", "metadatas"])
        documents = [doc or "" for doc in (payload.get("documents") or [])]
        metadatas = list(payload.get("metadatas") or [])
        index = BM25Index(documents, metadatas)
        _BM25_CACHE[signature] = index
        logger.info("BM25 索引已构建：%d 个片段", len(documents))
        return index

    @staticmethod
    def _key(result: RetrievalResult) -> str:
        return f"{result.source_path}\x1f{result.text}"

    def retrieve(
        self,
        query: str,
        top_k: int,
        filters: FilterSet | None = None,
    ) -> list[RetrievalResult]:
        candidate_size = max(top_k, self.candidate_size)
        vector_results = self.vector.retrieve(query, candidate_size, filters=filters)
        try:
            bm25_results = self._index().retrieve(query, candidate_size, filters=filters)
        except Exception as exc:  # noqa: BLE001 - BM25 不可用时降级，不影响问答
            logger.warning("BM25 不可用，降级为向量检索：%s", exc)
            return vector_results[:top_k]

        fused: dict[str, dict[str, Any]] = {}
        for rank, result in enumerate(vector_results, start=1):
            entry = fused.setdefault(
                self._key(result),
                {"result": result, "score": 0.0, "vector_rank": None, "bm25_rank": None},
            )
            entry["score"] += 1.0 / (self.rrf_k + rank)
            entry["vector_rank"] = rank
        for rank, result in enumerate(bm25_results, start=1):
            entry = fused.setdefault(
                self._key(result),
                {"result": result, "score": 0.0, "vector_rank": None, "bm25_rank": None},
            )
            entry["score"] += 1.0 / (self.rrf_k + rank)
            entry["bm25_rank"] = rank

        ordered = sorted(fused.values(), key=lambda item: item["score"], reverse=True)
        results: list[RetrievalResult] = []
        for entry in ordered[:top_k]:
            result: RetrievalResult = entry["result"]
            meta = dict(result.metadata)
            meta["rrf_score"] = float(entry["score"])
            meta["vector_rank"] = entry["vector_rank"]
            meta["bm25_rank"] = entry["bm25_rank"]
            results.append(
                RetrievalResult(
                    text=result.text,
                    source_path=result.source_path,
                    score=float(entry["score"]),
                    metadata=meta,
                )
            )
        return results


def iter_sources(results: Iterable[RetrievalResult]) -> list[str]:
    """调试辅助：输出去重后的来源路径。"""
    seen: list[str] = []
    for result in results:
        if result.source_path not in seen:
            seen.append(result.source_path)
    return seen
