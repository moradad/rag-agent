# -*- coding: utf-8 -*-
"""按配置组装检索链路，集中管理降级策略。"""
from __future__ import annotations

import logging
from typing import Any

from app.core.config import get_settings
from app.retrieval.base import Retriever
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.query_rewrite import QueryRewriteRetriever
from app.retrieval.rerank import RerankRetriever
from app.retrieval.vector import VectorRetriever

logger = logging.getLogger("app.retrieval.factory")

SUPPORTED_MODES = {"vector", "hybrid"}


def build_retriever(
    collection: Any = None,
    settings: Any = None,
    mode: str | None = None,
    rerank: bool | None = None,
    rewrite: bool | None = None,
    rrf_k: int | None = None,
    candidate_size: int | None = None,
    rerank_top_n: int | None = None,
) -> Retriever:
    """创建检索器。默认 vector，rerank / rewrite 默认关闭，保持行为兼容。"""
    current = settings or get_settings()
    if collection is None:
        from embedding_utils import get_collection

        collection = get_collection()

    resolved_mode = (mode or getattr(current, "retrieval_mode", "vector") or "vector").strip().lower()
    if resolved_mode not in SUPPORTED_MODES:
        logger.warning("未知检索模式 %s，降级为 vector", resolved_mode)
        resolved_mode = "vector"

    if resolved_mode == "hybrid":
        retriever: Retriever = HybridRetriever(
            collection,
            rrf_k=rrf_k if rrf_k is not None else getattr(current, "retrieval_rrf_k", 60),
            candidate_size=(
                candidate_size
                if candidate_size is not None
                else getattr(current, "retrieval_candidate_size", 50)
            ),
        )
    else:
        retriever = VectorRetriever(collection)

    use_rewrite = getattr(current, "query_rewrite_enabled", False) if rewrite is None else rewrite
    if use_rewrite:
        retriever = QueryRewriteRetriever(retriever)

    use_rerank = getattr(current, "rerank_enabled", False) if rerank is None else rerank
    if use_rerank:
        retriever = RerankRetriever(
            retriever,
            top_n=rerank_top_n if rerank_top_n is not None else getattr(current, "rerank_top_n", 50),
        )

    logger.info("检索链路已构建：mode=%s rerank=%s rewrite=%s", resolved_mode, use_rerank, use_rewrite)
    return retriever
