# -*- coding: utf-8 -*-
"""构建“运维工单知识库”独立 collection。

仅使用公开/自建脱敏语料；不会触碰 FastAPI 历史 collection。
用法：
    python scripts/build_ops_kb.py --recreate
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.security.redaction import redact_text  # noqa: E402
from embedding_utils import get_client, get_embedding_function  # noqa: E402

DEFAULT_DATA_DIR = BASE_DIR / "Data_base" / "ops-kb-sample"
DEFAULT_COLLECTION = "ops_kb"


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text
    lines = text.splitlines()
    meta: dict[str, str] = {}
    index = 1
    while index < len(lines) and lines[index].strip() != "---":
        line = lines[index].strip()
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
        index += 1
    return meta, "\n".join(lines[index + 1 :]).strip()


def relative_source(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def chunk_markdown(path: Path, root: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(text)
    title = next((line[2:].strip() for line in body.splitlines() if line.startswith("# ")), path.stem)
    sections = re.split(r"(?m)^##\s+", body)
    rows: list[dict[str, Any]] = []
    for section in sections[1:]:
        lines = [line.strip() for line in section.splitlines() if line.strip()]
        if not lines:
            continue
        section_title = lines[0]
        content = "\n".join(lines[1:])
        doc = f"{title} / {section_title}\n{content}"
        safe_doc, count = redact_text(doc)
        rows.append(
            {
                "text": safe_doc,
                "source_path": relative_source(path, root),
                "meta": {
                    "kb_id": "ops-kb-sample",
                    "doc_type": meta.get("doc_type", "runbook"),
                    "system": meta.get("system", "通用"),
                    "component": meta.get("component", "unknown"),
                    "severity": meta.get("severity", "P3"),
                    "env": meta.get("env", "通用"),
                    "status": meta.get("status", "未知"),
                    "ticket_id": "",
                    "redacted": "1" if count else "0",
                },
            }
        )
    return rows


def parse_tickets(path: Path, root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        raw = (
            f"{item.get('title', '')}\n"
            f"现象：{item.get('description', '')}\n"
            f"处理：{item.get('resolution', '')}"
        )
        safe, count = redact_text(raw)
        rows.append(
            {
                "text": safe,
                "source_path": relative_source(path, root),
                "meta": {
                    "kb_id": "ops-kb-sample",
                    "doc_type": "ticket",
                    "system": item.get("system", "通用"),
                    "component": item.get("component", "unknown"),
                    "severity": item.get("severity", "P3"),
                    "env": item.get("env", "通用"),
                    "status": item.get("status", "未知"),
                    "ticket_id": item.get("ticket_id", ""),
                    "created_at": item.get("created_at", ""),
                    "redacted": "1" if count else "0",
                },
            }
        )
    return rows


def parse_assets(path: Path, root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for item in csv.DictReader(handle):
            raw = f"{item['system']} / {item['component']}（{item['env']}）：{item['description']}。负责人：{item['owner']}"
            safe, count = redact_text(raw)
            rows.append(
                {
                    "text": safe,
                    "source_path": relative_source(path, root),
                    "meta": {
                        "kb_id": "ops-kb-sample",
                        "doc_type": "asset",
                        "system": item.get("system", "通用"),
                        "component": item.get("component", "unknown"),
                        "severity": "",
                        "env": item.get("env", "通用"),
                        "status": "生效",
                        "ticket_id": "",
                        "redacted": "1" if count else "0",
                    },
                }
            )
    return rows


def collect_rows(data_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pattern in ("runbooks/**/*.md", "sop/**/*.md"):
        for path in sorted(data_dir.glob(pattern)):
            rows.extend(chunk_markdown(path, data_dir))
    tickets = data_dir / "tickets" / "tickets.jsonl"
    if tickets.exists():
        rows.extend(parse_tickets(tickets, data_dir))
    assets = data_dir / "assets" / "systems.csv"
    if assets.exists():
        rows.extend(parse_assets(assets, data_dir))
    return rows


def normalize_meta(meta: dict[str, Any]) -> dict[str, Any]:
    return {key: ("未知" if value is None else str(value)) for key, value in meta.items()}


def make_id(row: dict[str, Any], index: int) -> str:
    seed = f"{row['source_path']}|{index}|{row['text'][:80]}"
    return hashlib.sha1(seed.encode("utf-8")).hexdigest()[:20]


def main() -> int:
    parser = argparse.ArgumentParser(description="构建运维工单知识库")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--recreate", action="store_true", help="删除并重建目标 collection")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    rows = collect_rows(data_dir)
    if not rows:
        print(f"[ERROR] 未从 {data_dir} 读到任何语料")
        return 1

    ids = [make_id(row, index) for index, row in enumerate(rows)]
    documents = [row["text"] for row in rows]
    metadatas = [normalize_meta(row["meta"] | {"source_path": row["source_path"]}) for row in rows]

    client = get_client()
    existing = {collection.name for collection in client.list_collections()}
    if args.recreate and args.collection in existing:
        client.delete_collection(args.collection)
        existing.discard(args.collection)

    if args.collection in existing:
        collection = client.get_collection(args.collection, embedding_function=get_embedding_function())
    else:
        collection = client.create_collection(
            args.collection,
            embedding_function=get_embedding_function(),
            metadata={
                "kb_id": "ops-kb-sample",
                "scene": "ops",
                "built_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "doc_count": str(len({row["source_path"] for row in rows})),
                "chunk_count": str(len(rows)),
                "redaction": "enabled",
            },
        )

    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    print(f"[OK] collection={args.collection} chunks={len(rows)} documents={len({row['source_path'] for row in rows})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
