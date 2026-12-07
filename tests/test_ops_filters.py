# -*- coding: utf-8 -*-
"""结构化过滤测试。"""
from __future__ import annotations

from types import SimpleNamespace

from app.retrieval import FilterSet, HybridRetriever, VectorRetriever, build_retriever
from app.retrieval.base import RetrievalResult


class FilterCollection:
    def __init__(self):
        self.name = "ops"
        self.documents = ["支付超时处理", "数据库慢查询", "网络延迟排查"]
        self.metadatas = [
            {"source_path": "a.md", "system": "支付系统", "severity": "P1"},
            {"source_path": "b.md", "system": "支付系统", "severity": "P2"},
            {"source_path": "c.md", "system": "网络平台", "severity": "P2"},
        ]
        self.last_kwargs = {}

    def query(self, query_texts, n_results, include=None, **kwargs):  # noqa: ARG002
        self.last_kwargs = kwargs
        where = kwargs.get("where")
        indices = list(range(len(self.documents)))
        if where:
            conditions = where.get("$and", [where])
            indices = [
                index
                for index in indices
                if all(self.metadatas[index].get(key) == value for condition in conditions for key, value in condition.items())
            ]
        indices = indices[:n_results]
        return {
            "documents": [[self.documents[index] for index in indices]],
            "metadatas": [[self.metadatas[index] for index in indices]],
            "distances": [[0.1] * len(indices)],
        }

    def get(self, include=None):  # noqa: ARG002
        return {"documents": self.documents, "metadatas": self.metadatas}

    def count(self):
        return len(self.documents)


def test_filter_set_allowlist_and_where():
    filters = FilterSet.from_mapping({"system": "支付系统", "severity": "P1", "evil": "$or"})
    assert filters.as_dict() == {"system": "支付系统", "severity": "P1"}
    assert filters.to_chroma_where() == {"$and": [{"system": "支付系统"}, {"severity": "P1"}]}
    assert filters.matches({"system": "支付系统", "severity": "P1"})
    assert not filters.matches({"system": "支付系统", "severity": "P2"})


def test_vector_retriever_only_passes_where_when_filters_present():
    collection = FilterCollection()
    VectorRetriever(collection).retrieve("超时", 3)
    assert "where" not in collection.last_kwargs
    VectorRetriever(collection).retrieve("超时", 3, filters=FilterSet(system="支付系统"))
    assert collection.last_kwargs["where"] == {"system": "支付系统"}


def test_hybrid_retriever_filters_bm25_results():
    results = HybridRetriever(FilterCollection()).retrieve(
        "支付", 3, filters=FilterSet(system="网络平台")
    )
    assert [result.source_path for result in results] == ["c.md"]


def test_build_retriever_passes_filters_to_wrapper():
    class Delegate:
        def __init__(self):
            self.filters = None

        def retrieve(self, query, top_k, filters=None):  # noqa: ARG002
            self.filters = filters
            return [RetrievalResult("ok", "a.md")]

    delegate = Delegate()
    from app.retrieval.rerank import RerankRetriever

    reranker = SimpleNamespace(rerank=lambda q, items, k: items[:k])
    wrapped = RerankRetriever(delegate, reranker=reranker)
    wrapped.retrieve("q", 1, filters=FilterSet(system="支付系统"))
    assert delegate.filters.system == "支付系统"


def test_factory_default_mode_is_vector():
    settings = SimpleNamespace(
        retrieval_mode="vector",
        retrieval_rrf_k=60,
        retrieval_candidate_size=50,
        rerank_enabled=False,
        rerank_top_n=50,
        query_rewrite_enabled=False,
    )
    assert isinstance(build_retriever(FilterCollection(), settings=settings), VectorRetriever)
