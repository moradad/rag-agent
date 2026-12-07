# -*- coding: utf-8 -*-
"""接口层测试：不访问网络、不加载 embedding、不调用真实 LLM。

运行：
    python -m pytest tests/ -q
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

import app.main as main
from app.retrieval.base import RetrievalResult
from app.services import usage
from app.tools.builtin import build_tools


class FakeAgent:
    """替身图：只需要 chat/stream 用到的三个方法。"""

    def __init__(self, answer: str = "fake answer"):
        self.answer = answer

    def get_state(self, config):  # noqa: ARG002
        return SimpleNamespace(values={"messages": []}, next=())

    def invoke(self, payload, config):  # noqa: ARG002
        return {"messages": [AIMessage(content=self.answer)]}

    def stream(self, payload, config, stream_mode=None):  # noqa: ARG002
        yield "messages", (AIMessageChunk(content="fake "), {})
        yield "messages", (AIMessageChunk(content="answer"), {})


class ToolFakeAgent(FakeAgent):
    """带工具调用与结果的替身，用于验证 tool 事件。"""

    def stream(self, payload, config, stream_mode=None):  # noqa: ARG002
        yield "messages", (AIMessageChunk(content="ok"), {})
        yield "updates", {
            "agent": {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "calculator",
                                "args": {"expression": "1+1"},
                                "id": "call-1",
                                "type": "tool_call",
                            }
                        ],
                    )
                ]
            }
        }
        yield "updates", {
            "tools": {
                "messages": [
                    ToolMessage(
                        content="结果：2",
                        name="calculator",
                        tool_call_id="call-1",
                    )
                ]
            }
        }


@pytest.fixture(autouse=True)
def reset_usage():
    """每个用例前后清空限流计数，避免相互污染。"""
    usage.reset()
    yield
    usage.reset()


@pytest.fixture()
def client():
    return TestClient(main.app)


def test_root_returns_chat_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "FastAPI 中文文档" in response.text


def test_api_info(client):
    response = client.get("/api")
    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "rag-agent API"
    assert "/docs" in body["docs"]
    assert any("/feedback" in item for item in body["endpoints"])


def test_api_info_exposes_profiles_and_scenes(client):
    body = client.get("/api").json()
    assert body["profiles"] == ["demo", "offline"]
    assert body["scenes"] == ["fastapi", "ops"]
    assert "ticket_id" in body["filter_schema"]


def test_ops_schema(client):
    response = client.get("/ops/schema")
    assert response.status_code == 200
    body = response.json()
    assert body["scene"] == "ops"
    assert "collection" in body
    assert "ticket_id" in body["filter_fields"]


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"ok", "degraded"}
    assert "chunk_count" in body
    assert response.headers.get("X-Request-ID")
    assert response.headers.get("X-Elapsed-Ms")


def test_invalid_message_returns_unified_422(client):
    response = client.post("/chat", json={"message": ""})
    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "invalid_request"


def test_chat_with_fake_agent(client, monkeypatch):
    monkeypatch.setattr(main, "get_agent", lambda: FakeAgent("hello"))
    response = client.post("/chat", json={"message": "hi", "thread_id": "t1"})
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["answer"] == "hello"
    assert body["thread_id"] == "legacy:t1"
    assert body["request_id"]


def test_chat_with_scene_filters(client, monkeypatch):
    monkeypatch.setattr(main, "get_agent", lambda *args, **kwargs: FakeAgent("ops answer"))
    response = client.post(
        "/chat",
        json={
            "message": "payment-api 超时怎么定位？",
            "profile": "demo",
            "scene": "ops",
            "filters": {"system": "支付系统", "severity": "P1"},
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "ops answer"
    assert body["profile"] == "demo"
    assert body["scene"] == "ops"
    assert body["filters"]["system"] == "支付系统"


def test_session_issue_and_cookie(client):
    response = client.get("/session")
    assert response.status_code == 200
    body = response.json()
    token = body["session_id"]
    assert token.count(".") == 2
    assert response.headers["X-Session-Token"] == token
    assert "rag_session" in response.headers.get("set-cookie", "")
    assert response.headers.get("Cache-Control") == "no-store"


def test_session_cookie_fallback(client, monkeypatch):
    monkeypatch.setattr(main, "get_agent", lambda: FakeAgent())
    token = client.get("/session").json()["session_id"]
    sid = token.split(".")[0]
    response = client.post("/chat", json={"message": "hi"})
    assert response.status_code == 200
    assert response.json()["thread_id"] == sid


def test_prompt_identity_and_builtin_label():
    from app.tools.builtin import SYSTEM_PROMPT

    assert "FastAPI 中文文档" in SYSTEM_PROMPT
    assert "模型内置知识（未联网核实，可能过期）" in SYSTEM_PROMPT


def test_invalid_explicit_session_rejected(client):
    response = client.post(
        "/chat",
        json={"message": "hi"},
        headers={"X-Session-Token": "bad.token.value"},
    )
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_session"


def test_two_sessions_are_isolated(client, monkeypatch):
    class RecordingAgent(FakeAgent):
        def __init__(self):
            super().__init__("ok")
            self.threads = []

        def invoke(self, payload, config):  # noqa: ARG002
            self.threads.append(config["configurable"]["thread_id"])
            return super().invoke(payload, config)

    agent = RecordingAgent()
    monkeypatch.setattr(main, "get_agent", lambda: agent)

    token1 = client.get("/session").json()["session_id"]
    token2 = client.get("/session").json()["session_id"]
    first = client.post(
        "/chat", json={"message": "a"}, headers={"X-Session-Token": token1}
    )
    second = client.post(
        "/chat", json={"message": "b"}, headers={"X-Session-Token": token2}
    )
    assert first.status_code == 200
    assert second.status_code == 200
    assert len(set(agent.threads)) == 2
    assert all(not item.startswith("legacy:") for item in agent.threads)


def test_legacy_thread_id_still_works(client, monkeypatch):
    monkeypatch.setattr(main, "get_agent", lambda: FakeAgent())
    response = client.post("/chat", json={"message": "hi", "thread_id": "legacy-x"})
    assert response.status_code == 200
    assert response.json()["thread_id"] == "legacy:legacy-x"


def test_strict_mode_ignores_legacy_thread_id(client, monkeypatch):
    monkeypatch.setenv("SESSION_STRICT", "1")
    monkeypatch.setattr(main, "get_agent", lambda: FakeAgent())
    response = client.post("/chat", json={"message": "hi", "thread_id": "legacy-x"})
    assert response.status_code == 200
    assert response.json()["thread_id"] != "legacy:legacy-x"
    assert response.headers.get("X-Session-Token")


def test_chat_stream_emits_events(client, monkeypatch):
    monkeypatch.setattr(main, "get_agent", lambda: FakeAgent())
    response = client.post(
        "/chat/stream", json={"message": "hi", "thread_id": "stream-1"}
    )
    assert response.status_code == 200
    text = response.text
    assert "event: token" in text
    assert "event: done" in text
    assert "request_id" in text


def test_chat_stream_emits_tool_events(client, monkeypatch):
    monkeypatch.setattr(main, "get_agent", lambda: ToolFakeAgent())
    response = client.post(
        "/chat/stream", json={"message": "1+1", "thread_id": "tool-1"}
    )
    assert response.status_code == 200
    text = response.text
    assert "event: tool" in text
    assert "calculator" in text
    assert "结果：2" in text


def test_search_tool_refuses_low_confidence(monkeypatch):
    class DummyCollection:
        def query(self, query_texts, n_results, include=None):  # noqa: ARG002
            return {
                "documents": [["低相关片段"]],
                "metadatas": [[{"source_path": "tutorial/cors.md"}]],
                "distances": [[0.30]],
            }

    monkeypatch.setenv("RETRIEVAL_MAX_DISTANCE", "0.20")
    tools = build_tools(DummyCollection())
    search = next(t for t in tools if t.name == "search_knowledge_base")
    output = search.invoke({"query": "cors"})
    assert "未检索到足够相关" in output
    assert "来源" not in output


def test_search_tool_passes_high_confidence(monkeypatch):
    class DummyCollection:
        def query(self, query_texts, n_results, include=None):  # noqa: ARG002
            return {
                "documents": [["CORS 中间件用法"]],
                "metadatas": [[{"source_path": "tutorial/cors.md"}]],
                "distances": [[0.10]],
            }

    monkeypatch.setenv("RETRIEVAL_MAX_DISTANCE", "0.20")
    tools = build_tools(DummyCollection())
    search = next(t for t in tools if t.name == "search_knowledge_base")
    output = search.invoke({"query": "cors"})
    assert "来源：tutorial/cors.md" in output


def test_health_exposes_provider_without_secret(client):
    response = client.get("/health")
    body = response.json()
    assert "llm_provider" in body
    assert "llm_base_url_host" in body
    assert "deepseek_api_key" not in json.dumps(body)


def test_search_tool_includes_source():
    class DummyCollection:
        def query(self, query_texts, n_results, include=None):  # noqa: ARG002
            return {
                "documents": [["CORS 中间件用法"]],
                "metadatas": [[{"source_path": "tutorial/cors.md"}]],
            }

    tools = build_tools(DummyCollection())
    search = next(t for t in tools if t.name == "search_knowledge_base")
    output = search.invoke({"query": "cors"})
    assert "来源：tutorial/cors.md" in output


def test_search_tool_delegates_to_retrieval_layer(monkeypatch):
    class FakeRetriever:
        def retrieve(self, query, top_k):  # noqa: ARG002
            return [RetrievalResult("片段正文", "tutorial/cors.md", 0.5, {"distance": 0.1})]

    monkeypatch.setattr("app.tools.builtin.build_retriever", lambda collection: FakeRetriever())
    tools = build_tools(object())
    search = next(t for t in tools if t.name == "search_knowledge_base")
    output = search.invoke({"query": "cors"})
    assert "片段正文" in output
    assert "来源：tutorial/cors.md" in output


def test_rate_limit_returns_429(client, monkeypatch):
    monkeypatch.setenv("DEMO_RATE_PER_HOUR", "1")
    monkeypatch.setattr(main, "get_agent", lambda: FakeAgent())
    first = client.post("/chat", json={"message": "hi", "thread_id": "rl-1"})
    assert first.status_code == 200

    second = client.post("/chat", json={"message": "again", "thread_id": "rl-2"})
    assert second.status_code == 429
    body = second.json()
    assert body["error"]["code"] == "rate_limited"
    assert second.headers.get("Retry-After")


def test_metrics_counts_requests(client, monkeypatch):
    monkeypatch.setattr(main, "get_agent", lambda: FakeAgent())
    client.post("/chat", json={"message": "hi", "thread_id": "m-1"})

    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.json()
    assert body["requests_today"] >= 1
    assert body["tokens_today_estimated"] >= 1
    assert body["limits"]["per_hour"] >= 1


def test_feedback_writes_jsonl(client, monkeypatch, tmp_path):
    monkeypatch.setenv("FEEDBACK_DIR", str(tmp_path))
    response = client.post(
        "/feedback",
        json={
            "request_id": "req-1",
            "rating": 2,
            "reason": "答非所问",
            "question": "怎么配 CORS",
            "answer": "无关回答",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["feedback_id"]

    lines = (tmp_path / "feedback.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["request_id"] == "req-1"
    assert record["rating"] == 2
    assert record["reason"] == "答非所问"
    assert record["feedback_id"] == body["feedback_id"]


def test_feedback_requires_request_id(client):
    response = client.post("/feedback", json={"rating": 5})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
