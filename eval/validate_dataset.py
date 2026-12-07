# -*- coding: utf-8 -*-
"""评测集校验：在跑评测之前先确认"题目本身是合法的"。

校验项：
  1. 正样本必填字段齐全（id/question/expected_source/keywords/difficulty/type）；
  2. id 全局唯一；
  3. expected_source 必须在当前 collection 的 source_path 集合中存在；
  4. 每题至少 2 个关键词真的出现在该文件的片段里（防止"关键词根本不在库"的假失败）；
  5. 负样本不得带 expected_source，且必须带 expect。

用法：
    $env:COLLECTION_NAME="fastapi_zh"; $env:PYTHONIOENCODING="utf-8"
    python eval/validate_dataset.py
    python eval/validate_dataset.py --collection fastapi_zh
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

DEFAULT_DATASET = Path(__file__).resolve().parent / "datasets" / "seed.yaml"
VALID_DIFFICULTY = {"L1", "L2", "L3"}
VALID_TYPES = {"concept", "howto", "param", "edge", "compare", "multihop"}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="评测集校验")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--collection", default=None)
    parser.add_argument(
        "--min-keywords",
        type=int,
        default=2,
        help="每题至少多少个关键词必须出现在目标文件中（默认 2）",
    )
    args = parser.parse_args()

    if args.collection:
        os.environ["COLLECTION_NAME"] = args.collection

    from embedding_utils import get_client

    dataset = yaml.safe_load(Path(args.dataset).read_text(encoding="utf-8"))
    cases = dataset.get("cases") or []
    negatives = dataset.get("negatives") or []
    collection_name = args.collection or (dataset.get("corpus") or {}).get("collection") or os.getenv("COLLECTION_NAME", "rag_demo")

    collection = get_client().get_collection(collection_name)
    all_metas = collection.get(include=["metadatas"]).get("metadatas") or []
    paths = {str((m or {}).get("source_path") or "") for m in all_metas}
    paths.discard("")

    print("=" * 72)
    print("  评测集校验")
    print("=" * 72)
    print(f"  数据集    : {dataset.get('name', '-')}")
    print(f"  collection: {collection_name}（{collection.count()} 片段 / {len(paths)} 个文件）")
    print(f"  正样本    : {len(cases)} 条 / 负样本: {len(negatives)} 条")
    print("-" * 72)

    errors: list[str] = []
    seen_ids: set[str] = set()

    for case in cases:
        cid = str(case.get("id", "<无 id>"))
        if cid in seen_ids:
            errors.append(f"[{cid}] id 重复")
        seen_ids.add(cid)

        for field in ("question", "expected_source", "keywords", "difficulty", "type"):
            if not case.get(field):
                errors.append(f"[{cid}] 缺少字段 {field}")

        if case.get("difficulty") not in VALID_DIFFICULTY:
            errors.append(f"[{cid}] difficulty 非法: {case.get('difficulty')}")
        if case.get("type") not in VALID_TYPES:
            errors.append(f"[{cid}] type 非法: {case.get('type')}")

        source = str(case.get("expected_source") or "").replace("\\", "/")
        if not source:
            continue
        if source not in paths:
            errors.append(f"[{cid}] expected_source 不存在: {source}")
            continue

        chunks = collection.get(
            where={"source_path": source}, include=["documents"]
        ).get("documents") or []
        joined = "\n".join(chunks)
        found = [kw for kw in case.get("keywords", []) if kw in joined]
        if len(found) < args.min_keywords:
            errors.append(
                f"[{cid}] 关键词覆盖不足（{len(found)}/{args.min_keywords}）: "
                f"{case.get('keywords')}，仅命中 {found}"
            )

    for case in negatives:
        cid = str(case.get("id", "<无 id>"))
        if cid in seen_ids:
            errors.append(f"[{cid}] id 重复")
        seen_ids.add(cid)
        if case.get("expected_source"):
            errors.append(f"[{cid}] 负样本不应带 expected_source")
        if not case.get("expect"):
            errors.append(f"[{cid}] 负样本缺少 expect")

    if errors:
        print(f"  ❌ 发现 {len(errors)} 个问题：")
        for item in errors:
            print(f"     - {item}")
        print("=" * 72)
        return 1

    print("  ✅ 校验通过：字段、id、目标文件、关键词覆盖全部合法")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
