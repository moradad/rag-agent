# -*- coding: utf-8 -*-
"""多工具 ReAct Agent —— Gradio 演示入口（薄封装）。

工具、提示词与图构建已迁到 ``app/``：
  - ``app/tools/builtin.py``：4 个工具 + SYSTEM_PROMPT
  - ``app/services/agent.py``：build_agent / get_agent / extract_tool_trace

本文件只保留 Gradio 交互与 Human-in-the-loop 恢复逻辑，供 ``python agent_react.py`` 演示；
HTTP 入口见 ``app/main.py``（/health、/chat、/chat/stream）。

可用工具：
  1. search_knowledge_base — 本地知识库向量检索
  2. execute_python_code   — 沙箱执行 Python 代码（子进程 + 超时 + 临时目录隔离）
  3. calculator            — 安全数学计算（字符白名单）
  4. get_current_time      — 获取当前日期时间
"""
from __future__ import annotations

import os

from langgraph.types import Command

from app.services.agent import extract_tool_trace, get_agent

# 保持模块级 graph，兼容 test_tools.py 的 `import agent_react as agent; agent.graph`
graph = get_agent()


if __name__ == "__main__":
    import gradio as gr

    from logger_utils import log_interaction

    def chat(message, history, request: gr.Request):
        config = {"configurable": {"thread_id": request.session_hash}}

        # MemorySaver 会把整段会话历史一并返回，先记录本轮开始前的消息数，
        # 用于只统计「本轮新增」的工具调用。
        state = graph.get_state(config)
        msgs_before = len(state.values.get("messages", []))
        resuming = bool(state.next)

        # 上一轮触发了 Human-in-the-loop 中断时，本次输入作为「审批答复」恢复执行
        if resuming:
            result = graph.invoke(Command(resume=message), config=config)
        else:
            result = graph.invoke({"messages": [("user", message)]}, config=config)

        if "__interrupt__" in result:
            info = result["__interrupt__"][0].value
            return (
                "⚠️ **需要人工确认**\n\n"
                f"{info.get('question', '检测到风险操作')}\n\n"
                f"```python\n{info.get('code', '')}\n```\n\n"
                "请回复「确认」继续执行，回复其他内容则中止。"
            )

        answer = result["messages"][-1].content

        start = max(0, msgs_before - 1) if resuming else msgs_before
        trace = extract_tool_trace(result["messages"][start:])

        log_interaction(
            {
                "question": message,
                "answer": answer,
                "route": "react_tools",
                "tool_calls": trace,
                "answer_length": len(answer),
            }
        )

        if trace:
            answer += "\n\n---\n🔧 **工具调用链**：" + " → ".join(f"`{t}`" for t in trace)
        return answer

    port = int(os.getenv("AGENT_PORT", "7862"))
    gr.ChatInterface(
        fn=chat,
        title="多工具 ReAct Agent（LangGraph ToolNode）",
        description="LLM 自主调度工具：知识库检索 / 代码执行 / 计算器 / 时间查询",
    ).launch(share=False, server_port=port)
