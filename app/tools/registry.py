# -*- coding: utf-8 -*-
"""工具注册表：为 HTTP / Gradio / 后续 MCP Server 提供统一的工具元数据。

只保存元数据与可调用对象，不导入任何具体工具，避免循环依赖。
"""
from __future__ import annotations

from typing import Any

_REGISTRY: dict[str, dict[str, Any]] = {}


def _parameters_schema(tool_obj: Any) -> dict[str, Any]:
    """兼容 pydantic v1/v2 与不同 langchain-core 版本。"""
    schema = getattr(tool_obj, "args_schema", None)
    if schema is not None:
        if hasattr(schema, "model_json_schema"):
            try:
                return schema.model_json_schema()
            except Exception:  # noqa: BLE001 - 兜底到 args，不让注册失败
                pass
        if hasattr(schema, "schema"):
            try:
                return schema.schema()
            except Exception:  # noqa: BLE001
                pass
    return dict(getattr(tool_obj, "args", {}) or {})


def register_tool(tool_obj: Any) -> None:
    _REGISTRY[tool_obj.name] = {
        "name": tool_obj.name,
        "description": tool_obj.description,
        "parameters": _parameters_schema(tool_obj),
        "callable": tool_obj,
    }


def register_tools(tools: list[Any]) -> None:
    for tool_obj in tools:
        register_tool(tool_obj)


def list_tools() -> list[dict[str, Any]]:
    """返回可序列化的工具元数据（不含 callable），供文档与 MCP schema 使用。"""
    return [
        {key: value for key, value in spec.items() if key != "callable"}
        for spec in _REGISTRY.values()
    ]


def get_tool(name: str) -> dict[str, Any] | None:
    return _REGISTRY.get(name)


def clear_registry() -> None:
    """重建 Agent（例如切换知识库）时清空，避免残留旧 collection 的工具。"""
    _REGISTRY.clear()
