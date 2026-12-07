# -*- coding: utf-8 -*-
"""FastAPI 接口层：/health、/chat、/chat/stream。

设计边界（本步骤刻意不做）：
  - 不启用 CORS、不做鉴权、不做多租户/限流；
  - 默认只绑定 127.0.0.1，公网部署与备案在 P0-1 再做；
  - 记忆仍是进程内 MemorySaver，重启即丢（P1 换 Redis checkpointer）。
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.core.config import ConfigError, collection_for_scene, get_settings
from app.retrieval.filters import FilterSet
from app.services.agent import (
    CollectionNotFoundError,
    extract_tool_trace,
    get_agent,
)
from app.services.feedback import append_feedback
from app.services.session import (
    SESSION_COOKIE,
    InvalidSessionError,
    issue_session,
    verify_session,
)
from app.services.usage import (
    DemoLimitError,
    check_and_reserve,
    client_key,
    record_usage,
    snapshot,
)
from embedding_utils import EMBEDDING_MODEL, get_client, get_embedding_function
from logger_utils import log_interaction

logger = logging.getLogger("app.api")

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _warmup() -> None:
    """后台预热：embedding 模型首次加载约 10s，放到启动阶段消化。

    WARMUP=0 可关闭（例如单元测试或不需要交互的批处理）。
    """
    started = time.perf_counter()
    try:
        get_embedding_function()
        get_agent()  # 编译图 + 建 LLM 客户端；无 Key 时抛错，仅记录日志
        logger.info("warmup done in %.1fs", time.perf_counter() - started)
    except Exception as exc:  # noqa: BLE001 - 预热失败不应阻止服务启动
        logger.warning("warmup skipped after %.1fs: %s", time.perf_counter() - started, exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("WARMUP", "1") != "0":
        threading.Thread(target=_warmup, name="warmup", daemon=True).start()
    yield


app = FastAPI(
    title="rag-agent API",
    version="0.1.0",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/docs", include_in_schema=False)
def custom_docs():
    """使用本地 Swagger 资源，避免国内拉 jsdelivr 卡十几秒。"""
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=f"{app.title} - Swagger UI",
        swagger_js_url="/static/swagger/swagger-ui-bundle.js",
        swagger_css_url="/static/swagger/swagger-ui.css",
        swagger_favicon_url="/static/swagger/favicon.png",
    )


# ---------- 根路由：聊天页面 ----------
@app.get("/", include_in_schema=False)
def index():
    """返回聊天页面；页面缺失时返回可读错误，不影响 /docs。"""
    page = STATIC_DIR / "index.html"
    if not page.is_file():
        return _error("ui_missing", "聊天页面不存在，请检查 app/static/index.html", 500)
    return FileResponse(page)


@app.get("/api")
def api_info() -> dict[str, Any]:
    """服务信息（原根路由的 JSON），方便脚本与监控读取。"""
    return {
        "service": "rag-agent API",
        "version": app.version,
        "docs": "/docs",
        "endpoints": [
            "GET /session",
            "GET /health",
            "POST /chat",
            "POST /chat/stream",
            "POST /feedback",
        ],
        "note": "浏览器访问 / 是聊天页；交互式调试请打开 /docs",
        "profiles": ["demo", "offline"],
        "scenes": ["fastapi", "ops"],
        "default_profile": get_settings().app_profile,
        "default_scene": get_settings().scene,
        "filter_schema": ["kb_id", "doc_type", "system", "component", "severity", "env", "status", "ticket_id"],
    }


@app.get("/ops/schema")
def ops_schema() -> dict[str, Any]:
    """运维场景过滤字段与集合说明，供前端与脚本自适应。"""
    settings = get_settings()
    return {
        "scene": "ops",
        "collection": settings.ops_collection_name,
        "filter_fields": [
            "kb_id",
            "doc_type",
            "system",
            "component",
            "severity",
            "env",
            "status",
            "ticket_id",
        ],
        "sample_filters": {
            "system": "支付系统",
            "component": "payment-api",
            "severity": "P1",
            "env": "生产",
            "status": "已修复",
        },
    }


@app.api_route("/session", methods=["GET", "POST"])
def create_session(http_request: Request):
    """签发新会话；响应头与 Cookie 同时下发。"""
    token = issue_session()
    response = JSONResponse({"session_id": token, "expires_in": get_settings().session_ttl_seconds})
    response.headers["Cache-Control"] = "no-store"
    _attach_session(response, token, http_request)
    return response


# ---------- 请求/响应模型 ----------
class ChatRequest(BaseModel):
    message: str = Field(min_length=1)
    thread_id: str | None = None
    # 服务端签发的会话令牌；旧客户端可继续只传 thread_id
    session: str | None = None
    # 人工确认结果：确认则继续执行被 interrupt 的代码，其他值则中止
    resume: str | bool | None = None
    # 双 profile 与垂直场景：不传时完全保持旧行为
    profile: str | None = None
    scene: str | None = None
    filters: dict[str, str] | None = None


class ChatResponse(BaseModel):
    status: Literal["ok", "interrupted"]
    thread_id: str
    request_id: str | None = None
    answer: str | None = None
    tool_calls: list[str] = Field(default_factory=list)
    interrupt: dict[str, Any] | None = None
    profile: str | None = None
    scene: str | None = None
    filters: dict[str, str] | None = None


class FeedbackRequest(BaseModel):
    request_id: str = Field(min_length=1)
    rating: int | None = Field(default=None, ge=1, le=5)
    reason: str | None = None
    question: str | None = None
    answer: str | None = None
    profile: str | None = None
    scene: str | None = None


# ---------- 中间件：request_id ----------
@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    started = time.perf_counter()
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    request.state.started = started
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Elapsed-Ms"] = f"{(time.perf_counter() - started) * 1000:.0f}"
    return response


# ---------- 统一错误结构 ----------
def _error(code: str, message: str, status_code: int) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_request: Request, exc: RequestValidationError):
    first = exc.errors()[0] if exc.errors() else {}
    message = first.get("msg", "请求参数不合法")
    return _error("invalid_request", message, 422)


@app.exception_handler(ConfigError)
async def config_error_handler(_request: Request, exc: ConfigError):
    return _error("llm_not_configured", str(exc), 503)


@app.exception_handler(CollectionNotFoundError)
async def collection_error_handler(_request: Request, exc: CollectionNotFoundError):
    return _error("collection_unavailable", str(exc), 503)


@app.exception_handler(DemoLimitError)
async def demo_limit_handler(_request: Request, exc: DemoLimitError):
    return JSONResponse(
        status_code=429,
        content={"error": {"code": "rate_limited", "message": str(exc)}},
        headers={"Retry-After": str(exc.retry_after)},
    )


@app.exception_handler(InvalidSessionError)
async def invalid_session_handler(_request: Request, exc: InvalidSessionError):
    return _error("invalid_session", str(exc), 401)


@app.exception_handler(Exception)
async def unhandled_error_handler(_request: Request, exc: Exception):
    logger.exception("unhandled error: %s", exc)
    return _error("internal_error", "服务内部错误，请查看服务端日志", 500)


# ---------- 工具函数 ----------
def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def _interrupt_from_result(result: dict[str, Any]) -> dict[str, Any] | None:
    raw = result.get("__interrupt__")
    if not raw:
        return None
    item = raw[0]
    value = getattr(item, "value", item)
    return value if isinstance(value, dict) else {"question": str(value)}


def _tool_events(node_payload: Any):
    """从 updates 的节点输出里提取工具调用/结果，供前端展示执行过程。"""
    if not isinstance(node_payload, dict):
        return
    messages = node_payload.get("messages") or []
    if not isinstance(messages, (list, tuple)):
        messages = [messages]
    for msg in messages:
        for call in getattr(msg, "tool_calls", None) or []:
            yield {
                "status": "call",
                "name": call.get("name", "tool"),
                "args": call.get("args", {}),
            }
        if msg.__class__.__name__ == "ToolMessage":
            yield {
                "status": "result",
                "name": getattr(msg, "name", "tool"),
                "preview": str(getattr(msg, "content", ""))[:600],
            }


def _interrupt_from_state(state: Any) -> dict[str, Any] | None:
    for task in getattr(state, "tasks", ()) or ():
        for intr in getattr(task, "interrupts", ()) or ():
            value = getattr(intr, "value", None)
            if isinstance(value, dict):
                return value
    return None


def _resolve_scene(request: ChatRequest) -> str:
    settings = get_settings()
    scene = (request.scene or settings.scene).strip().lower()
    return scene if scene in {"fastapi", "ops"} else "fastapi"


def _resolve_profile(request: ChatRequest) -> str:
    settings = get_settings()
    profile = (request.profile or settings.app_profile).strip().lower()
    return profile if profile in {"demo", "offline"} else "demo"


def _message_with_filters(request: ChatRequest) -> tuple[str, dict[str, str] | None]:
    filters = FilterSet.from_mapping(request.filters)
    if filters.empty:
        return request.message, None
    parts = [f"{key}={value}" for key, value in filters.as_dict().items()]
    return f"【当前过滤条件：{'，'.join(parts)}】{request.message}", filters.as_dict()


def _build_payload(request: ChatRequest, resuming: bool, message: str | None = None):
    text = message if message is not None else request.message
    if request.resume is not None:
        return Command(resume=request.resume)
    if resuming:
        return Command(resume=text)
    return {"messages": [("user", text)]}


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _resolve_thread_id(
    request: ChatRequest, http_request: Request
) -> tuple[str, str | None]:
    """解析会话，返回 (thread_id, 新签发的令牌或 None)。

    - 显式 header/body 令牌无效：401，不静默换会话，避免用户以为还在原对话；
    - Cookie 无效：忽略并重签，避免过期 Cookie 锁死用户；
    - 旧 thread_id：legacy:{id}，仅在 SESSION_STRICT 未开启时允许。
    """
    explicit = http_request.headers.get("X-Session-Token") or request.session
    if explicit:
        sid = verify_session(explicit)
        if not sid:
            raise InvalidSessionError("会话令牌无效或已过期，请刷新页面")
        return sid, None

    cookie_token = http_request.cookies.get(SESSION_COOKIE)
    if cookie_token:
        sid = verify_session(cookie_token)
        if sid:
            return sid, None

    if not get_settings().session_strict and request.thread_id:
        return f"legacy:{request.thread_id}", None

    token = issue_session()
    return token.split(".", 1)[0], token


def _attach_session(response: Response, token: str, http_request: Request) -> None:
    """把新签发的令牌同时写入响应头与 Cookie。"""
    response.headers["X-Session-Token"] = token
    response.set_cookie(
        SESSION_COOKIE,
        token,
        httponly=True,
        samesite="lax",
        path="/",
        secure=http_request.url.scheme == "https",
    )


def _elapsed_ms(http_request: Request) -> int:
    started = getattr(http_request.state, "started", None)
    if started is None:
        return 0
    return int((time.perf_counter() - started) * 1000)


# ---------- /health ----------
def _provider_info(base_url: str) -> tuple[str, str]:
    """只暴露 provider 类型与 host，不返回完整 URL（可能含凭据）。"""
    host = urlparse(base_url).hostname or ""
    if "deepseek" in host:
        return "deepseek", host
    if host in {"127.0.0.1", "localhost", "::1"}:
        return "local", host
    return "custom", host


@app.get("/health")
def health() -> dict[str, Any]:
    """探活接口：不加载 embedding 模型，也不调用 LLM。"""
    settings = get_settings()
    provider, provider_host = _provider_info(settings.llm_base_url)
    active_collection = collection_for_scene(settings)
    info: dict[str, Any] = {
        "status": "ok",
        "profile": settings.app_profile,
        "scene": settings.scene,
        "collection": active_collection,
        "llm_configured": bool(settings.deepseek_api_key),
        "llm_model": settings.llm_model,
        "llm_provider": provider,
        "llm_base_url_host": provider_host,
        "chunk_count": 0,
        "embedding_model": EMBEDDING_MODEL,
    }
    try:
        collection = get_client().get_collection(active_collection)
        info["chunk_count"] = collection.count()
        meta = dict(collection.metadata or {})
        info["embedding_model"] = meta.get("embedding_model", EMBEDDING_MODEL)
        info["built_at"] = meta.get("built_at")
    except Exception as exc:  # noqa: BLE001 - 探活不抛 5xx，交给上层判断
        info["status"] = "degraded"
        info["error"] = str(exc)[:200]
    return info


# ---------- /metrics ----------
@app.get("/metrics")
def metrics() -> dict[str, Any]:
    """演示环境用量聚合（不返回具体 IP，也没有鉴权，仅本机/隧道使用）。"""
    return snapshot()


# ---------- /chat ----------
@app.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest, http_request: Request, response: Response
) -> ChatResponse:
    """单次问答；触发 HITL 时返回 status=interrupted。"""
    settings = get_settings()
    request_id = getattr(http_request.state, "request_id", "-")
    thread_id, new_token = _resolve_thread_id(request, http_request)
    if new_token:
        _attach_session(response, new_token, http_request)
    scene = _resolve_scene(request)
    profile = _resolve_profile(request)
    effective_message, active_filters = _message_with_filters(request)
    ip = client_key(http_request)
    check_and_reserve(ip, len(request.message))
    if request.scene is None and request.profile is None:
        agent = get_agent()
    else:
        agent = get_agent(collection_for_scene(settings, scene), scene)
    config = {
        "configurable": {
            "thread_id": thread_id,
            "scene": scene,
            "profile": profile,
            "filters": active_filters,
        }
    }

    state = agent.get_state(config)
    messages_before = len(state.values.get("messages", []))
    resuming = bool(state.next)

    result = agent.invoke(_build_payload(request, resuming, effective_message), config)

    interrupt_info = _interrupt_from_result(result)
    if interrupt_info is not None:
        record_usage(ip, len(request.message), 0)
        log_interaction(
            {
                "question": effective_message,
                "answer": "",
                "route": "api_chat",
                "status": "interrupted",
                "request_id": request_id,
                "session_id": thread_id,
                "elapsed_ms": _elapsed_ms(http_request),
                "thread_id": thread_id,
                "collection": settings.collection_name,
                "profile": profile,
                "scene": scene,
                "filters": active_filters,
            }
        )
        return ChatResponse(
            status="interrupted",
            thread_id=thread_id,
            request_id=request_id,
            interrupt=interrupt_info,
            profile=profile,
            scene=scene,
            filters=active_filters,
        )

    start = max(0, messages_before - 1) if resuming else messages_before
    trace = extract_tool_trace(result["messages"][start:])
    answer = _message_text(result["messages"][-1].content)
    record_usage(ip, len(request.message), len(answer))

    log_interaction(
        {
            "question": effective_message,
            "answer": answer,
            "route": "api_chat",
            "tool_calls": trace,
            "answer_length": len(answer),
            "request_id": request_id,
            "session_id": thread_id,
            "elapsed_ms": _elapsed_ms(http_request),
            "thread_id": thread_id,
            "collection": settings.collection_name,
            "profile": profile,
            "scene": scene,
            "filters": active_filters,
        }
    )
    return ChatResponse(
        status="ok",
        thread_id=thread_id,
        request_id=request_id,
        answer=answer,
        tool_calls=trace,
        profile=profile,
        scene=scene,
        filters=active_filters,
    )


# ---------- /chat/stream ----------
@app.post("/chat/stream")
def chat_stream(request: ChatRequest, http_request: Request) -> StreamingResponse:
    """SSE 流式问答；不支持 messages 流式时自动降级为一次性输出。"""
    settings = get_settings()
    thread_id, new_token = _resolve_thread_id(request, http_request)
    scene = _resolve_scene(request)
    profile = _resolve_profile(request)
    effective_message, active_filters = _message_with_filters(request)
    ip = client_key(http_request)
    check_and_reserve(ip, len(request.message))
    if request.scene is None and request.profile is None:
        agent = get_agent()
    else:
        agent = get_agent(collection_for_scene(settings, scene), scene)
    config = {
        "configurable": {
            "thread_id": thread_id,
            "scene": scene,
            "profile": profile,
            "filters": active_filters,
        }
    }
    request_id = getattr(http_request.state, "request_id", "-")

    state = agent.get_state(config)
    messages_before = len(state.values.get("messages", []))
    resuming = bool(state.next)
    payload = _build_payload(request, resuming, effective_message)

    def event_stream():
        sent_any = False
        interrupt_info: dict[str, Any] | None = None
        answer_parts: list[str] = []
        try:
            try:
                for mode, item in agent.stream(
                    payload, config, stream_mode=["messages", "updates"]
                ):
                    if mode == "messages":
                        chunk, _meta = item
                        if getattr(chunk, "type", "") not in ("ai", "AIMessageChunk"):
                            continue
                        text = _message_text(getattr(chunk, "content", ""))
                        if text:
                            sent_any = True
                            answer_parts.append(text)
                            yield _sse("token", {"text": text})
                    elif mode == "updates":
                        if isinstance(item, dict):
                            if "__interrupt__" in item:
                                interrupt_info = _interrupt_from_result(item)
                            else:
                                for node_payload in item.values():
                                    for tool_event in _tool_events(node_payload):
                                        yield _sse("tool", tool_event)
            except (TypeError, ValueError) as exc:
                logger.warning("stream_mode=messages 不可用，降级为一次性输出: %s", exc)
                if not sent_any:
                    result = agent.invoke(payload, config)
                    interrupt_info = _interrupt_from_result(result)
                    if interrupt_info is None:
                        text = _message_text(result["messages"][-1].content)
                        sent_any = bool(text)
                        answer_parts.append(text)
                        if text:
                            yield _sse("token", {"text": text})

            if interrupt_info is None:
                pending = agent.get_state(config)
                if getattr(pending, "next", None):
                    interrupt_info = _interrupt_from_state(pending)

            if interrupt_info is not None:
                yield _sse("interrupt", interrupt_info)
                log_interaction(
                    {
                        "question": effective_message,
                        "answer": "".join(answer_parts),
                        "route": "api_chat_stream",
                        "status": "interrupted",
                        "request_id": request_id,
                        "session_id": thread_id,
                        "elapsed_ms": _elapsed_ms(http_request),
                        "thread_id": thread_id,
                        "collection": settings.collection_name,
                        "profile": profile,
                        "scene": scene,
                        "filters": active_filters,
                    }
                )
            else:
                answer = "".join(answer_parts)
                log_interaction(
                    {
                        "question": effective_message,
                        "answer": answer,
                        "route": "api_chat_stream",
                        "answer_length": len(answer),
                        "streamed": sent_any,
                        "request_id": request_id,
                        "session_id": thread_id,
                        "elapsed_ms": _elapsed_ms(http_request),
                        "thread_id": thread_id,
                        "collection": settings.collection_name,
                        "profile": profile,
                        "scene": scene,
                        "filters": active_filters,
                    }
                )
            yield _sse(
                "done",
                {
                    "thread_id": thread_id,
                    "request_id": request_id,
                    "profile": profile,
                    "scene": scene,
                    "filters": active_filters,
                },
            )
        except Exception as exc:  # noqa: BLE001 - SSE 已经开始，只能以事件返回错误
            logger.exception("stream error: %s", exc)
            yield _sse("error", {"code": "internal_error", "message": str(exc)})
            yield _sse("done", {"thread_id": thread_id, "request_id": request_id})
        finally:
            # 客户端中途断开也会走到这里，避免"断开即免费"
            record_usage(ip, len(request.message), len("".join(answer_parts)))

    response = StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            "X-Request-ID": request_id,
        },
    )
    if new_token:
        _attach_session(response, new_token, http_request)
    return response


# ---------- /feedback ----------
@app.post("/feedback")
def feedback(payload: FeedbackRequest, http_request: Request) -> dict[str, Any]:
    """记录一条用户反馈；request_id 用于与 /chat 的响应关联。"""
    http_request_id = getattr(http_request.state, "request_id", "-")
    feedback_id = append_feedback(
        {
            "request_id": payload.request_id,
            "rating": payload.rating,
            "reason": payload.reason,
            "question": payload.question,
            "answer": payload.answer,
            "http_request_id": http_request_id,
            "profile": payload.profile,
            "scene": payload.scene,
        }
    )
    return {
        "status": "ok",
        "feedback_id": feedback_id,
        "request_id": payload.request_id,
    }


if __name__ == "__main__":
    import uvicorn

    current = get_settings()
    uvicorn.run(
        "app.main:app", host=current.api_host, port=current.api_port, reload=False
    )
