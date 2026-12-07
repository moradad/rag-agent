# -*- coding: utf-8 -*-
"""运维语料解析与脱敏测试。"""
from __future__ import annotations

from pathlib import Path

from scripts.build_ops_kb import (
    DEFAULT_DATA_DIR,
    chunk_markdown,
    collect_rows,
    parse_frontmatter,
    parse_tickets,
)


def test_parse_frontmatter():
    meta, body = parse_frontmatter("---\nsystem: 支付系统\n---\n# 手册\n## 现象\n超时")
    assert meta["system"] == "支付系统"
    assert "## 现象" in body


def test_chunk_markdown_adds_metadata_and_redacts(tmp_path: Path):
    path = tmp_path / "runbook.md"
    path.write_text(
        "---\nsystem: 支付系统\ncomponent: payment-api\nseverity: P1\ndoc_type: runbook\n---\n"
        "# 超时手册\n## 现象\n联系 13800001234\n",
        encoding="utf-8",
    )
    rows = chunk_markdown(path, tmp_path)
    assert rows
    assert rows[0]["meta"]["system"] == "支付系统"
    assert rows[0]["meta"]["doc_type"] == "runbook"
    assert "13800001234" not in rows[0]["text"]
    assert rows[0]["meta"]["redacted"] == "1"


def test_parse_tickets_redacts_pii_and_keeps_filters(tmp_path: Path):
    path = tmp_path / "tickets.jsonl"
    path.write_text(
        '{"ticket_id":"INC-9001","system":"支付系统","component":"payment-api","severity":"P1","env":"生产","status":"已修复","title":"超时","description":"邮箱 ops@example.com","resolution":"回滚"}\n',
        encoding="utf-8",
    )
    rows = parse_tickets(path, tmp_path)
    assert len(rows) == 1
    meta = rows[0]["meta"]
    assert meta["ticket_id"] == "INC-9001"
    assert meta["severity"] == "P1"
    assert "ops@example.com" not in rows[0]["text"]


def test_collect_rows_reads_default_sample():
    rows = collect_rows(DEFAULT_DATA_DIR)
    assert len(rows) >= 20
    assert {row["meta"]["doc_type"] for row in rows} >= {"runbook", "ticket", "sop", "asset"}
    assert all(row["source_path"] for row in rows)
