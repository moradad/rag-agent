# -*- coding: utf-8 -*-
"""M4 检索层单测：不加载真实模型、不访问网络。"""
from __future__ import annotations

from types import SimpleNamespace

from app.retrieval import (
    CrossEncoderReranker,
    HybridRetriever,
    QueryRewriteRetriever,
    RerankRetriever,
    VectorRetriever,
    build_retriever,
)
from app.retrieval.base import RetrievalResult
from app.retrieval.hybrid import tokenize


class FakeCollection:
    def __init__(self, documents, metadatas, distances=None):
        self.documents = documents
        self.metadatas = metadatas
        self.distances = distances
        self.name = "fake"
        self.query_calls: list[dict] = []

    def query(self, query_texts, n_results, include=None):  # noqa: ARG002
        self.query_calls.append({"query": query_texts[0], "n_results": n_results})
        response = {
            "documents": [self.documents[:n_results]],
            "metadatas": [self.metadatas[:n_results]],
        }
        if self.distances is not None:
            response["distances"] = [self.distances[:n_results]]
        return response

    def get(self, include=None):  # noqa: ARG002
        return {"documents": self.documents, "metadatas": self.metadatas}

    def count(self):
        return len(self.documents)


class FakeRetriever:
    def __init__(self, results):
        self.results = results
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query, top_k):
        self.calls.append((query, top_k))
        return self.results[:top_k]


def test_vector_retriever_preserves_source_and_distance():
    collection = FakeCollection(
        ["CORS 用法"],
        [{"source_path": "tutorial/cors.md"}],
        [0.25],
    )
    results = VectorRetriever(collection).retrieve("cors", 5)
    assert len(results) == 1
    assert results[0].source_path == "tutorial/cors.md"
    assert results[0].metadata["distance"] == 0.25
    assert collection.query_calls[0]["n_results"] == 5


def test_tokenize_keeps_identifiers_and_chinese():
    tokens = tokenize("用 CORSMiddleware 配 置 跨域")
    assert "corsmiddleware" in tokens
    assert "跨域" in tokens


def test_hybrid_retriever_fuses_vector_and_bm25():
    documents = [
        "CORSMiddleware allow_origins 跨域配置",
        "APIRouter include_router 拆分路由",
        "response_model 过滤输出字段",
    ]
    metadatas = [
        {"source_path": "tutorial/cors.md"},
        {"source_path": "tutorial/bigger-applications.md"},
        {"source_path": "tutorial/response-model.md"},
    ]
    retriever = HybridRetriever(FakeCollection(documents, metadatas, [0.3, 0.2, 0.1]), rrf_k=60)
    results = retriever.retrieve("APIRouter", 3)
    assert results[0].source_path == "tutorial/bigger-applications.md"
    assert "rrf_score" in results[0].metadata
    assert "vector_rank" in results[0].metadata
    assert "bm25_rank" in results[0].metadata


def test_hybrid_falls_back_to_vector_when_get_missing():
    class VectorOnlyCollection(FakeCollection):
        def get(self, include=None):  # noqa: ARG002
            raise RuntimeError("get unavailable")

    collection = VectorOnlyCollection(
        ["片段一"],
        [{"source_path": "a.md"}],
        [0.1],
    )
    results = HybridRetriever(collection).retrieve("q", 2)
    assert [result.source_path for result in results] == ["a.md"]


def test_rerank_retriever_reorders_candidates():
    results = [RetrievalResult("a", "a.md"), RetrievalResult("b", "b.md")]
    reranker = SimpleNamespace(rerank=lambda query, items, top_k: list(reversed(items))[:top_k])
    wrapped = RerankRetriever(FakeRetriever(results), reranker=reranker, top_n=10)
    assert [item.source_path for item in wrapped.retrieve("q", 2)] == ["b.md", "a.md"]


def test_cross_encoder_falls_back_when_model_unavailable(monkeypatch):
    reranker = CrossEncoderReranker(model_name="missing-model")
    monkeypatch.setattr(reranker, "_load", lambda: (_ for _ in ()).throw(RuntimeError("no model")))
    results = [RetrievalResult("a", "a.md"), RetrievalResult("b", "b.md")]
    assert [item.source_path for item in reranker.rerank("q", results, 2)] == ["a.md", "b.md"]
    assert reranker._failed is True
    assert [item.source_path for item in reranker.rerank("q", results, 2)] == ["a.md", "b.md"]


def test_query_rewrite_uses_rewritten_query():
    rewriter = SimpleNamespace(rewrite=lambda query: query + " CORSMiddleware")
    delegate = FakeRetriever([RetrievalResult("片段", "tutorial/cors.md")])
    wrapped = QueryRewriteRetriever(delegate, rewriter=rewriter)
    wrapped.retrieve("跨域", 1)
    assert delegate.calls == [("跨域 CORSMiddleware", 1)]


def test_build_retriever_defaults_to_vector_and_respects_switches():
    settings = SimpleNamespace(
        retrieval_mode="vector",
        retrieval_rrf_k=60,
        retrieval_candidate_size=50,
        rerank_enabled=False,
        rerank_top_n=50,
        query_rewrite_enabled=False,
    )
    collection = FakeCollection(["片段"], [{"source_path": "a.md"}], [0.1])
    assert isinstance(build_retriever(collection, settings=settings), VectorRetriever)
    assert isinstance(
        build_retriever(collection, settings=settings, mode="hybrid"),
        HybridRetriever,
    )
    wrapped = build_retriever(collection, settings=settings, mode="hybrid", rerank=True, rewrite=True)
    assert isinstance(wrapped, RerankRetriever)
    assert isinstance(wrapped.delegate, QueryRewriteRetriever)
