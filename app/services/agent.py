# -*- coding: utf-8 -*-
"""Agent 服务层：把图的构建从"模块导入时"搬到"显式调用时"。

对外只暴露两个函数：
    build_agent(collection_name=None) -> 图   每次新建（含新的 MemorySaver）
    get_agent(collection_name=None)   -> 图   进程内按 collection 缓存

这样 FastAPI、Gradio、后续 MCP 可以共用同一套构建逻辑，而导入模块不会校验 Key、不会连库。
"""
from __future__ import annotations

import threading
from typing import Any

from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.core.config import collection_for_scene, get_settings, resolve_api_key
from app.tools.builtin import build_system_prompt, build_tools
from embedding_utils import get_collection


class AgentBuildError(RuntimeError):
    """Agent 构建失败（配置缺失、知识库不存在等）。"""


class CollectionNotFoundError(AgentBuildError):
    """指定的 collection 不存在或无法打开。"""


_AGENTS: dict[tuple[str, str], Any] = {}
_AGENTS_LOCK = threading.Lock()


def _resolve_collection_name(collection_name: str | None, scene: str | None = None) -> str:
    settings = get_settings()
    if collection_name:
        return collection_name
    if scene:
        return collection_for_scene(settings, scene)
    return settings.collection_name


def _build_llm() -> ChatOpenAI:
    settings = get_settings()
    api_key = resolve_api_key(settings)  # ConfigError 由接口层转 503
    return ChatOpenAI(
        model=settings.llm_model,
        api_key=api_key,
        base_url=settings.llm_base_url,
        temperature=0.2,
    )


def build_agent(collection_name: str | None = None, scene: str | None = None):
    """构建一个新的 Agent（新的记忆），不做缓存。

    惰性副作用都在这里：连 collection、建 LLM、编译图。
    """
    resolved = _resolve_collection_name(collection_name, scene)
    resolved_scene = (scene or get_settings().scene).strip().lower()
    try:
        collection = get_collection(resolved)
    except Exception as exc:  # chroma 的异常类型随版本变化，统一转成可读错误
        raise CollectionNotFoundError(f"知识库不存在或无法打开: {resolved}") from exc

    tools = build_tools(collection)
    llm_with_tools = _build_llm().bind_tools(tools)
    system_prompt = build_system_prompt(resolved_scene)

    def call_model(state: MessagesState):
        messages = [SystemMessage(content=system_prompt)] + state["messages"]
        return {"messages": [llm_with_tools.invoke(messages)]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", call_model)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=MemorySaver())


def get_agent(collection_name: str | None = None, scene: str | None = None):
    """按 (collection, scene) 缓存已编译的图。

    MemorySaver 随图一起复用，同一 thread_id 的多轮对话才能连续；
    多副本共享记忆属于 P1（Redis checkpointer）。
    """
    resolved = _resolve_collection_name(collection_name, scene)
    resolved_scene = (scene or get_settings().scene).strip().lower()
    key = (resolved, resolved_scene)
    with _AGENTS_LOCK:
        agent = _AGENTS.get(key)
        if agent is None:
            agent = build_agent(resolved, resolved_scene)
            _AGENTS[key] = agent
    return agent


def reset_agents() -> None:
    """清空缓存（测试或运行时切换知识库后调用）。"""
    with _AGENTS_LOCK:
        _AGENTS.clear()


def extract_tool_trace(messages) -> list[str]:
    """提取本轮新增的工具调用链，供接口返回与日志使用。"""
    trace = []
    for msg in messages:
        for call in getattr(msg, "tool_calls", None) or []:
            args = call.get("args", {})
            brief = ", ".join(f"{k}={str(v)[:40]}" for k, v in args.items())
            trace.append(f"{call['name']}({brief})")
    return trace
