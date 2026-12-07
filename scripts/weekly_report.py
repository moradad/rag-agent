# -*- coding: utf-8 -*-
"""从问答日志与反馈生成周报（Markdown）。

用法：
    python scripts/weekly_report.py
    python scripts/weekly_report.py --days 30
    python scripts/weekly_report.py --logs-dir logs --out docs/reports

只做聚合，不把回答正文写入报告；坏 Case 只保留问题、评分与原因。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

BASE_DIR = Path(__file__).resolve().parents[1]


def parse_date(value: str) -> date | None:
    try:
        return datetime.strptime(value[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def iter_logs(logs_dir: Path, start: date, end: date) -> Iterable[dict[str, Any]]:
    for path in sorted(logs_dir.glob("*.jsonl")):
        day = parse_date(path.stem)
        if day is None or day < start or day > end or path.name == "feedback.jsonl":
            continue
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def iter_feedback(path: Path, start: date, end: date) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            day = parse_date(row.get("created_at", ""))
            if day is None or day < start or day > end:
                continue
            yield row


def p95(values: list[int]) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))]


def is_refusal(answer: str) -> bool:
    return any(mark in (answer or "") for mark in ("未收录", "未检索到", "知识库未"))


def tool_name(call: str) -> str:
    return (call or "").split("(", 1)[0]


def build_report(
    records: list[dict[str, Any]], feedback: list[dict[str, Any]], start: date, end: date
) -> str:
    total = len(records)
    sessions = {
        row.get("session_id") or row.get("thread_id")
        for row in records
        if row.get("session_id") or row.get("thread_id")
    }
    refusals = sum(1 for row in records if is_refusal(row.get("answer", "")))
    elapsed = [
        int(row["elapsed_ms"])
        for row in records
        if isinstance(row.get("elapsed_ms"), (int, float))
    ]
    bad_cases = [
        row
        for row in feedback
        if row.get("rating") in (1, 2) or (row.get("reason") or "").strip()
    ]
    questions = Counter(
        (row.get("question") or "").strip()
        for row in records
        if (row.get("question") or "").strip()
    )
    tools = Counter(
        tool_name(call)
        for row in records
        for call in (row.get("tool_calls") or [])
        if call
    )

    week = f"{end.isocalendar().year}-W{end.isocalendar().week:02d}"
    lines = [
        f"# 周报 {week}（{start.isoformat()} ~ {end.isoformat()}）",
        "",
        "## 概览",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 总提问 | {total} |",
        f"| 唯一会话 | {len(sessions)} |",
        f"| 拒答（未收录/未检索到） | {refusals} |",
        f"| 坏 Case | {len(bad_cases)} |",
        f"| 平均耗时 | {round(sum(elapsed) / len(elapsed)) if elapsed else 0} ms |",
        f"| P95 耗时 | {p95(elapsed)} ms |",
        "",
        "### 工具调用",
        "",
    ]
    if tools:
        lines += ["| 工具 | 次数 |", "|---|---|"]
        lines += [f"| {name} | {count} |" for name, count in tools.most_common()]
    else:
        lines.append("（本周没有工具调用记录）")

    lines += ["", "## Top 问题", ""]
    if questions:
        lines += ["| 次数 | 问题 |", "|---|---|"]
        for question, count in questions.most_common(10):
            safe_question = question.replace("|", "\\|")[:100]
            lines.append(f"| {count} | {safe_question} |")
    else:
        lines.append("（本周没有提问记录）")

    lines += ["", "## 坏 Case", ""]
    if bad_cases:
        lines += ["| 时间 | 评分 | 原因 | 问题 |", "|---|---|---|---|"]
        for row in bad_cases[:20]:
            reason = (row.get("reason") or "").replace("|", "\\|")[:80]
            question = (row.get("question") or "").replace("|", "\\|")[:80]
            lines.append(
                f"| {row.get('created_at', '-')} | {row.get('rating', '-')} | {reason or '-'} | {question or '-'} |"
            )
    else:
        lines.append("（本周没有坏 Case）")

    lines += [
        "",
        "## 下周一个改动",
        "",
        "- （待填：从上面的坏 Case 里挑一个，改一处，下周复测）",
        "",
        "> 说明：本报告只做聚合，不包含回答正文；坏 Case 来自 `/feedback`。",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="生成问答周报")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--logs-dir", default=str(BASE_DIR / "logs"))
    parser.add_argument("--out", default=str(BASE_DIR / "docs" / "reports"))
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    end = date.today()
    start = end - timedelta(days=max(1, args.days) - 1)

    records = list(iter_logs(logs_dir, start, end))
    feedback = list(iter_feedback(logs_dir / "feedback.jsonl", start, end))
    if not records and not feedback:
        print(f"没有找到 {start} ~ {end} 的日志，跳过生成。")
        return 0

    content = build_report(records, feedback, start, end)
    week = f"{end.isocalendar().year}-W{end.isocalendar().week:02d}"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{week}.md"
    out_path.write_text(content, encoding="utf-8")

    print(f"已生成 {out_path}（{len(records)} 条日志 / {len(feedback)} 条反馈）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
