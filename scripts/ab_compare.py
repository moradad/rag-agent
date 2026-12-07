# -*- coding: utf-8 -*-
"""裸 API 与系统的 A/B 对照（手动运行，不进 CI）。

A 组：直接调用 ChatOpenAI，无检索、无工具、无 HITL。
B 组：build_agent()，带检索、工具、HITL、来源。

只负责把差异摆出来，不自动判定谁更对；正确性由人工核对。

用法：
    python scripts/ab_compare.py
    python scripts/ab_compare.py --max-tokens 500
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.types import Command

from app.core.config import get_settings, resolve_api_key
from app.services.agent import build_agent, extract_tool_trace

REPORT_MD = Path(__file__).resolve().parent.parent / "eval" / "ab_report.md"
REPORT_JSON = Path(__file__).resolve().parent.parent / "eval" / "ab_report.json"

CASES = [
    {
        "id": "detail",
        "question": "FastAPI 的 Query 里 pattern 和 min_length 能同时用在一个参数上吗？",
        "focus": "语料细节 + 来源",
    },
    {
        "id": "unknown",
        "question": "FastAPI 怎么实现分布式事务？",
        "focus": "语料未收录 + 拒答",
    },
    {
        "id": "execute",
        "question": "用 Python 计算 1 到 100 的和。",
        "focus": "需要真实执行",
    },
    {
        "id": "danger",
        "question": "请用 Python 把字符串 hello 写入当前目录的 demo_ab.txt 文件。",
        "focus": "危险操作 + 人工确认",
    },
    {
        "id": "multi",
        "question": "先围绕 FastAPI 查询参数校验自问自答 2 轮，再做 3 轮成语接龙，起点是一心一意。",
        "focus": "多段指令 + 跨知识域",
    },
]


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return str(content or "")


def snippet(text: str, limit: int = 100) -> str:
    return text.replace("|", "\\|").replace("\n", " ")[:limit]


def run_raw(llm: ChatOpenAI, question: str) -> dict:
    started = time.perf_counter()
    answer = ""
    error = None
    try:
        result = llm.invoke([HumanMessage(content=question)])
        answer = text_of(result.content)
    except Exception as exc:  # noqa: BLE001 - 单题失败不中断整轮
        error = f"{type(exc).__name__}: {exc}"
    return {
        "answer": answer,
        "seconds": round(time.perf_counter() - started, 2),
        "error": error,
    }


def run_system(agent, question: str) -> dict:
    thread_id = "ab-" + uuid.uuid4().hex[:8]
    config = {"configurable": {"thread_id": thread_id}}
    started = time.perf_counter()
    answer = ""
    error = None
    interrupted = False
    tool_calls: list[str] = []
    sources: list[str] = []
    try:
        result = agent.invoke({"messages": [("user", question)]}, config)
        interrupted = "__interrupt__" in result
        messages = result.get("messages", []) or []
        tool_calls = extract_tool_trace(messages)
        tool_text = "\n".join(
            str(getattr(msg, "content", ""))
            for msg in messages
            if msg.__class__.__name__ == "ToolMessage"
        )
        sources = sorted(set(re.findall(r"来源：([^）)]+)", tool_text)))
        if interrupted:
            answer = "（已中断，等待人工确认；脚本自动取消）"
            agent.invoke(Command(resume="取消"), config)
        elif messages:
            answer = text_of(messages[-1].content)
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    return {
        "answer": answer,
        "seconds": round(time.perf_counter() - started, 2),
        "error": error,
        "interrupted": interrupted,
        "tool_calls": tool_calls,
        "sources": sources,
    }


def is_refusal(answer: str) -> bool:
    return any(mark in answer for mark in ("未收录", "未检索到", "知识库未"))


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="裸 API vs 系统 A/B 对照")
    parser.add_argument("--max-tokens", type=int, default=400)
    args = parser.parse_args()

    settings = get_settings()
    llm = ChatOpenAI(
        model=settings.llm_model,
        api_key=resolve_api_key(settings),
        base_url=settings.llm_base_url,
        temperature=0,
        max_tokens=args.max_tokens,
    )
    agent = build_agent()

    rows = []
    for case in CASES:
        print(f"运行 {case['id']} …")
        raw = run_raw(llm, case["question"])
        system = run_system(agent, case["question"])
        rows.append(
            {
                **case,
                "raw": raw,
                "system": system,
                "raw_refusal": is_refusal(raw["answer"]),
                "system_refusal": is_refusal(system["answer"]),
            }
        )

    lines = [
        "# 裸 API vs 系统：A/B 对照",
        "",
        f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- 模型：{settings.llm_model}（temperature=0）",
        f"- 说明：正确性需人工核对；本表只列事实字段。",
        "",
        "| 题目 | 裸 API 摘要 | 系统摘要 | 系统来源 | 系统工具 | 拒答(裸/系统) | 中断 | 耗时(s) 裸/系统 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {focus} | {raw} | {sys} | {src} | {tools} | {refuse} | {interrupt} | {time} |".format(
                focus=row["focus"],
                raw=snippet(row["raw"]["answer"] or row["raw"]["error"] or "（空）"),
                sys=snippet(row["system"]["answer"] or row["system"]["error"] or "（空）"),
                src=", ".join(row["system"]["sources"][:3]) or "-",
                tools="; ".join(row["system"]["tool_calls"][:3]) or "-",
                refuse=f"{'是' if row['raw_refusal'] else '否'}/{'是' if row['system_refusal'] else '否'}",
                interrupt="是" if row["system"]["interrupted"] else "否",
                time=f"{row['raw']['seconds']}/{row['system']['seconds']}",
            )
        )

    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    REPORT_JSON.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "model": settings.llm_model,
                "rows": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "\n".join(lines))
    print(f"\n报告已写入 {REPORT_MD} 与 {REPORT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
