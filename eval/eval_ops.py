# -*- coding: utf-8 -*-
"""运维工单知识库场景评测：召回、过滤、溯源、PII 与负样本检查。

输出独立报告，不覆盖 FastAPI 的 seed_report.json / m4_report.json。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.retrieval import FilterSet, build_retriever  # noqa: E402
from app.security.redaction import redact_text  # noqa: E402
from embedding_utils import EMBEDDING_MODEL, get_collection  # noqa: E402

DEFAULT_DATASET = Path(__file__).resolve().parent / "datasets" / "ops_seed.yaml"
DEFAULT_COLLECTION = "ops_kb"
JSON_REPORT = Path(__file__).resolve().parent / "ops_seed_report.json"
MD_REPORT = Path(__file__).resolve().parent / "ops_seed_report.md"


def score_keywords(texts: list[str], keywords: list[str]) -> tuple[bool, set[str], int | None]:
    recalled: set[str] = set()
    first_rank: int | None = None
    for rank, text in enumerate(texts, start=1):
        for keyword in keywords:
            if keyword in (text or ""):
                recalled.add(keyword)
                if first_rank is None:
                    first_rank = rank
    return bool(recalled), recalled, first_rank


def score_file(metadatas: list[dict[str, Any]], expected: str | None) -> tuple[bool, int | None]:
    if not expected:
        return False, None
    for rank, meta in enumerate(metadatas, start=1):
        path = str((meta or {}).get("source_path", "")).replace("\\", "/")
        if path == expected or path.endswith("/" + expected):
            return True, rank
    return False, None


def retrieve_one(retriever: Any, question: str, top_k: int, filters: FilterSet | None):
    if filters is None or filters.empty:
        return retriever.retrieve(question, top_k)
    return retriever.retrieve(question, top_k, filters=filters)


def evaluate_mode(collection: Any, cases: list[dict[str, Any]], negatives: list[dict[str, Any]], k_values: list[int], mode: str) -> dict[str, Any]:
    retriever = build_retriever(collection, mode=mode, rerank=False, rewrite=False)
    cache: dict[str, list[Any]] = {}
    filter_ok: dict[str, bool] = {}
    per_case: list[dict[str, Any]] = []

    for case in cases:
        filters = FilterSet.from_mapping(case.get("filters"))
        results = retrieve_one(retriever, case["question"], max(k_values), filters)
        cache[case["id"]] = results
        filter_ok[case["id"]] = all(filters.matches(result.metadata) for result in results) if not filters.empty else True
        texts = [result.text for result in results]
        metas = [result.metadata for result in results]
        kw_hit, recalled, kw_rank = score_keywords(texts, case["keywords"])
        file_hit, file_rank = score_file(metas, case.get("expected_source"))
        per_case.append(
            {
                "id": case["id"],
                "question": case["question"],
                "filters": filters.as_dict(),
                "expected_source": case.get("expected_source"),
                "keywords": case["keywords"],
                "keyword_hit": kw_hit,
                "keyword_rank": kw_rank,
                "recalled": sorted(recalled),
                "file_hit": file_hit,
                "file_rank": file_rank,
                "filter_ok": filter_ok[case["id"]],
                "top1_source": metas[0].get("source_path") if metas else None,
            }
        )

    metrics = []
    for k in k_values:
        file_hits, kw_hits, recalls, rrs, filter_rates = [], [], [], [], []
        for case in cases:
            results = cache[case["id"]][:k]
            texts = [result.text for result in results]
            metas = [result.metadata for result in results]
            kw_hit, recalled, kw_rank = score_keywords(texts, case["keywords"])
            file_hit, _ = score_file(metas, case.get("expected_source"))
            file_hits.append(1.0 if file_hit else 0.0)
            kw_hits.append(1.0 if kw_hit else 0.0)
            recalls.append(len(recalled) / len(case["keywords"]))
            rrs.append(1.0 / kw_rank if kw_rank else 0.0)
            filter_rates.append(1.0 if filter_ok[case["id"]] else 0.0)
        metrics.append(
            {
                "k": k,
                "file_hit_rate": sum(file_hits) / len(file_hits),
                "hit_rate": sum(kw_hits) / len(kw_hits),
                "recall": sum(recalls) / len(recalls),
                "mrr": sum(rrs) / len(rrs),
                "filter_valid_rate": sum(filter_rates) / len(filter_rates),
            }
        )

    negative_rows = []
    for case in negatives:
        results = retrieve_one(retriever, case["question"], 1, None)
        top = results[0] if results else None
        negative_rows.append(
            {
                "id": case["id"],
                "question": case["question"],
                "expect": case.get("expect"),
                "top1_source": (top.metadata or {}).get("source_path") if top else None,
                "top1_distance": (top.metadata or {}).get("distance") if top else None,
                "top1": top.text[:120] if top else "",
            }
        )

    pii_hits = 0
    for results in cache.values():
        for result in results:
            _, count = redact_text(result.text)
            pii_hits += count

    missed = [row for row in per_case if not row["keyword_hit"] or not row["file_hit"]]
    return {
        "mode": mode,
        "metrics": metrics,
        "missed_cases": missed,
        "negatives": negative_rows,
        "pii_patterns_in_retrieved_text": pii_hits,
        "per_case": per_case,
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    modes = report["modes"]
    lines = [
        "# 运维工单知识库评测报告",
        "",
        f"生成时间：{report['generated_at']}",
        "",
        f"- collection：`{report['collection']}`",
        f"- 正样本：{report['test_set_size']} 条 / 负样本：{report['negative_size']} 条",
        "- 语料：公开/自建脱敏模拟数据；不覆盖 FastAPI 历史基线。",
        "",
        "## 多模式结果",
        "",
        "| 模式 | 页面 Top-1 | 页面 Top-3 | 关键词 Top-1 | 关键词 Top-5 | 过滤合规率 Top-5 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in modes:
        m1 = next((m for m in item["metrics"] if m["k"] == 1), {})
        m3 = next((m for m in item["metrics"] if m["k"] == 3), {})
        m5 = next((m for m in item["metrics"] if m["k"] == 5), {})
        lines.append(
            "| {mode} | {f1:.1%} | {f3:.1%} | {k1:.1%} | {k5:.1%} | {fr:.1%} |".format(
                mode=item["mode"],
                f1=m1.get("file_hit_rate", 0),
                f3=m3.get("file_hit_rate", 0),
                k1=m1.get("hit_rate", 0),
                k5=m5.get("hit_rate", 0),
                fr=m5.get("filter_valid_rate", 0),
            )
        )

    lines.extend(["", "## 结论", ""])
    best = max(modes, key=lambda item: next((m for m in item["metrics"] if m["k"] == 1), {}).get("file_hit_rate", 0))
    m1 = next((m for m in best["metrics"] if m["k"] == 1), {})
    lines.append(f"- 页面 Top-1 最佳模式：`{best['mode']}`，{m1.get('file_hit_rate', 0):.1%}。")
    lines.append(f"- 检索结果中残留 PII 模式数量：{best['pii_patterns_in_retrieved_text']}。")
    lines.append("- 负样本只记录 Top1，不做端到端拒答判定；拒答话术由场景化 system prompt 约束。")
    lines.extend(
        [
            "",
            "## 口径说明",
            "",
            "- 页面命中：Top-k 是否包含 `expected_source` 对应的工单/手册/SOP 文件。",
            "- 关键词命中：Top-k 片段是否包含人工标注关键词。",
            "- 过滤合规率：返回结果 metadata 是否全部满足用例声明的 filters。",
            "- 该报告证明的是垂直场景的检索与工程边界，不替代真实用户与线上成本数据。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="运维工单知识库评测")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--modes", default="vector,hybrid")
    args = parser.parse_args()

    dataset = yaml.safe_load(Path(args.dataset).read_text(encoding="utf-8"))
    cases = dataset.get("cases") or []
    negatives = dataset.get("negatives") or []
    k_values = dataset.get("k_values") or [1, 3, 5]
    collection = get_collection(args.collection)
    modes = [part.strip() for part in args.modes.split(",") if part.strip()]

    print("=" * 76)
    print("  运维工单知识库评测")
    print("=" * 76)
    print(f"  collection : {collection.name}（{collection.count()} chunks）")
    print(f"  embedding  : {EMBEDDING_MODEL}")
    print(f"  正/负样本  : {len(cases)} / {len(negatives)}")
    print(f"  模式       : {', '.join(modes)}")

    mode_reports = []
    for mode in modes:
        item = evaluate_mode(collection, cases, negatives, k_values, mode)
        mode_reports.append(item)
        print("-" * 76)
        print(f"  模式：{mode}")
        for row in item["metrics"]:
            print(
                f"  Top{row['k']:<2} 页面={row['file_hit_rate'] * 100:5.1f}%"
                f" 关键词={row['hit_rate'] * 100:5.1f}%"
                f" Recall={row['recall'] * 100:5.1f}%"
                f" 过滤合规={row['filter_valid_rate'] * 100:5.1f}%"
            )
        print(f"  PII 残留模式：{item['pii_patterns_in_retrieved_text']}")

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": dataset.get("name"),
        "collection": collection.name,
        "chunk_count": collection.count(),
        "embedding_model": EMBEDDING_MODEL,
        "test_set_size": len(cases),
        "negative_size": len(negatives),
        "k_values": k_values,
        "modes": mode_reports,
    }
    JSON_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(report, MD_REPORT)
    print("=" * 76)
    print(f"  📄 {JSON_REPORT}")
    print(f"  📄 {MD_REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
