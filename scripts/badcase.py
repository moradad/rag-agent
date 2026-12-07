# -*- coding: utf-8 -*-
"""从反馈日志导出坏 Case 清单（Markdown）。

用法：
    python scripts/badcase.py
    python scripts/badcase.py --max-rating 3 --output logs/badcases.md
    python scripts/badcase.py --all          # 不筛选，导出全部反馈

筛选规则（默认）：rating <= 3 或填写了 reason，视为需要复盘的坏 Case。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def default_input() -> Path:
    return Path(os.getenv("FEEDBACK_DIR", "logs")) / "feedback.jsonl"


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def is_bad_case(row: dict, max_rating: int) -> bool:
    rating = row.get("rating")
    if isinstance(rating, int) and rating <= max_rating:
        return True
    return bool((row.get("reason") or "").strip())


def render(rows: list[dict]) -> str:
    lines = [
        "# 坏 Case 清单",
        "",
        f"共 {len(rows)} 条。",
        "",
        "| 时间 | request_id | 评分 | 原因 | 问题 | 回答摘要 |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        question = (row.get("question") or "").replace("|", "\\|").replace("\n", " ")
        answer = (row.get("answer") or "").replace("|", "\\|").replace("\n", " ")
        reason = (row.get("reason") or "").replace("|", "\\|").replace("\n", " ")
        lines.append(
            "| {time} | {rid} | {rating} | {reason} | {q} | {a} |".format(
                time=row.get("created_at", "-"),
                rid=row.get("request_id", "-"),
                rating=row.get("rating", "-"),
                reason=reason[:80],
                q=question[:80],
                a=answer[:80],
            )
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="导出反馈中的坏 Case")
    parser.add_argument("--input", default=str(default_input()))
    parser.add_argument("--output", default=None, help="输出 Markdown 路径；不填则打印到终端")
    parser.add_argument("--max-rating", type=int, default=3)
    parser.add_argument("--all", action="store_true", help="导出全部反馈，不做筛选")
    args = parser.parse_args()

    rows = load_rows(Path(args.input))
    if not args.all:
        rows = [row for row in rows if is_bad_case(row, args.max_rating)]
    rows.sort(key=lambda row: row.get("created_at", ""), reverse=True)

    content = render(rows)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content, encoding="utf-8")
        print(f"已导出 {len(rows)} 条到 {out}")
    else:
        print(content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
