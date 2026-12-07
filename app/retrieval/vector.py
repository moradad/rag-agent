# -*- coding: utf-8 -*-
"""单路向量检索：保持与改造前 Chroma 查询行为一致。"""
from __future__ import annotations

from typing import Any

from app.retrieval.base import RetrievalResult, result_from_pair
from app.retrieval.filters import FilterSet


class VectorRetriever:
    def __init__(self, collection: Any):
        self.collection = collection

    def retrieve(
        self,
        query: str,
        top_k: int,
        filters: FilterSet | None = None,
    ) -> list[RetrievalResult]:
        query_kwargs: dict[str, Any] = {
            "query_texts": [query],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if filters is not None and not filters.empty:
            query_kwargs["where"] = filters.to_chroma_where()
        response = self.collection.query(**query_kwargs)
        docs = response.get("documents", [[]])[0] or []
        metas = response.get("metadatas", [[]])[0] or []
        distances = response.get("distances", [[]])[0] or []

        results: list[RetrievalResult] = []
        for index, doc in enumerate(docs):
            meta = dict(metas[index] or {}) if index < len(metas) else {}
            distance: float | None = None
            if index < len(distances):
                try:
                    distance = float(distances[index])
                except (TypeError, ValueError):
                    distance = None
            if distance is not None:
                meta["distance"] = distance
            score = 1.0 / (1.0 + distance) if distance is not None and distance >= 0 else -float(index)
            results.append(result_from_pair(doc, meta, score))
        return results
