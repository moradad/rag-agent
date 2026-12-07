# -*- coding: utf-8 -*-
"""检索置信度阈值校准：在正/负样本上扫描，用数据决定默认值。

背景：Chroma 默认距离度量是 l2，阈值与 embedding、库绑定。
不做拍脑袋的默认值：先扫描，只有"负样本能拒掉 ≥4/6 且页面 Hit@3 下降 ≤2pt"
才给出建议阈值；否则建议保持关闭（RETRIEVAL_MAX_DISTANCE 不设置）。

用法：
    python eval/calibrate_threshold.py --collection fastapi_zh
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

DEFAULT_DATASET = Path(__file__).resolve().parent / "datasets" / "seed.yaml"
REPORT_MD = Path(__file__).resolve().parent / "threshold_report.md"
REPORT_JSON = Path(__file__).resolve().parent / "threshold_report.json"


def build_rows(pos_cases, neg_distances, thresholds, ks):
    rows = []
    for threshold in thresholds:
        file_hits = {k: [] for k in ks}
        kw_hits = {k: [] for k in ks}
        returned = []

        for case in pos_cases:
            distance = case["top1_distance"]
            if threshold is not None and distance is not None and distance > threshold:
                for k in ks:
                    file_hits[k].append(0)
                    kw_hits[k].append(0)
                returned.append(0)
                continue

            docs, metas = case["docs"], case["metas"]
            for k in ks:
                file_hit, _ = _score_file(metas[:k], case["expected_source"])
                kw_hit, _, _ = _score_keywords(docs[:k], case["keywords"])
                file_hits[k].append(1 if file_hit else 0)
                kw_hits[k].append(1 if kw_hit else 0)
            returned.append(len(docs))

        refusal = 0
        if threshold is not None:
            refusal = sum(1 for d in neg_distances if d is not None and d > threshold)

        rows.append(
            {
                "threshold": threshold,
                "file_hit": {k: sum(v) / len(v) for k, v in file_hits.items()},
                "kw_hit": {k: sum(v) / len(v) for k, v in kw_hits.items()},
                "neg_refusal": refusal,
                "neg_total": len(neg_distances),
                "avg_chunks": round(sum(returned) / len(returned), 2),
            }
        )
    return rows


def _score_keywords(chunks, keywords):
    recalled = set()
    first_rank = None
    for rank, chunk in enumerate(chunks, start=1):
        text = chunk or ""
        for kw in keywords:
            if kw in text:
                recalled.add(kw)
                if first_rank is None:
                    first_rank = rank
    return bool(recalled), recalled, first_rank


def _score_file(metadatas, expected_source):
    if not expected_source:
        return False, None
    for rank, meta in enumerate(metadatas, start=1):
        path = str((meta or {}).get("source_path") or (meta or {}).get("source") or "")
        path = path.replace("\\", "/")
        if path == expected_source or path.endswith("/" + expected_source):
            return True, rank
    return False, None


def collect(collection, cases, negatives, max_k):
    pos_cases = []
    neg_distances = []
    for case in cases:
        result = collection.query(
            query_texts=[case["question"]],
            n_results=max_k,
            include=["documents", "metadatas", "distances"],
        )
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        pos_cases.append(
            {
                "id": case["id"],
                "question": case["question"],
                "keywords": case["keywords"],
                "expected_source": case.get("expected_source"),
                "docs": docs,
                "metas": metas,
                "top1_distance": distances[0] if distances else None,
            }
        )

    for case in negatives:
        result = collection.query(query_texts=[case["question"]], n_results=1)
        distances = (result.get("distances") or [[]])[0]
        neg_distances.append(distances[0] if distances else None)
    return pos_cases, neg_distances


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="检索阈值校准")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--collection", default=None)
    args = parser.parse_args()

    if args.collection:
        os.environ["COLLECTION_NAME"] = args.collection

    from embedding_utils import get_collection

    dataset = yaml.safe_load(Path(args.dataset).read_text(encoding="utf-8"))
    cases = dataset.get("cases") or []
    negatives = dataset.get("negatives") or []
    ks = dataset.get("k_values") or [1, 3, 5]
    max_k = max(ks)

    collection = get_collection()
    pos_cases, neg_distances = collect(collection, cases, negatives, max_k)

    baseline_rows = build_rows(pos_cases, neg_distances, [None], ks)
    baseline = baseline_rows[0]

    thresholds = [round(0.05 + 0.01 * i, 2) for i in range(41)]  # 0.05 ~ 0.45
    pos_distances = sorted(c["top1_distance"] for c in pos_cases if c["top1_distance"] is not None)
    neg_sorted = sorted(d for d in neg_distances if d is not None)
    for values in (pos_distances, neg_sorted):
        if values:
            for q in (0.5, 0.75, 0.9, 0.95):
                thresholds.append(round(values[int(q * (len(values) - 1))], 3))
    thresholds = sorted({round(value, 2) for value in thresholds})

    rows = build_rows(pos_cases, neg_distances, thresholds, ks)

    eligible = [
        row
        for row in rows
        if row["neg_refusal"] >= 4
        and baseline["file_hit"].get(3, 0) - row["file_hit"].get(3, 0) <= 0.02
    ]
    recommended = max(eligible, key=lambda r: (r["neg_refusal"], -r["threshold"])) if eligible else None

    print("=" * 78)
    print("  检索阈值校准")
    print("=" * 78)
    print(f"  collection : {collection.name}（{collection.count()} 片段）")
    print(f"  正样本     : {len(pos_cases)} / 负样本: {len(neg_distances)}")
    print(f"  基线 Hit@3 : 页面 {baseline['file_hit'].get(3, 0) * 100:.1f}%")
    print("-" * 78)
    print("  阈值   页面H@1  页面H@3  页面H@5  关键词H@3  拒答数  平均片段")
    for row in rows:
        if row["threshold"] is None:
            continue
        print(
            f"  {row['threshold']:<5.2f}"
            f"  {row['file_hit'].get(1, 0) * 100:7.1f}%"
            f"  {row['file_hit'].get(3, 0) * 100:7.1f}%"
            f"  {row['file_hit'].get(5, 0) * 100:7.1f}%"
            f"  {row['kw_hit'].get(3, 0) * 100:9.1f}%"
            f"  {row['neg_refusal']:>4}/{row['neg_total']}"
            f"  {row['avg_chunks']:>7.2f}"
        )

    print("-" * 78)
    if recommended:
        print(
            f"  建议阈值: {recommended['threshold']:.2f}"
            f"（拒答 {recommended['neg_refusal']}/{recommended['neg_total']}，"
            f"页面 Hit@3 {recommended['file_hit'].get(3, 0) * 100:.1f}%）"
        )
        print(f"  设置方式: $env:RETRIEVAL_MAX_DISTANCE=\"{recommended['threshold']:.2f}\"")
    else:
        print("  建议: 保持关闭（没有阈值能同时保住 Hit@3 且拒掉 ≥4 条负样本）")

    REPORT_JSON.write_text(
        json.dumps(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "collection": collection.name,
                "baseline": baseline,
                "rows": rows,
                "recommended": recommended["threshold"] if recommended else None,
                "rule": "neg_refusal >= 4/6 且 file_hit@3 下降 <= 2pt",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        "# 检索阈值校准报告",
        "",
        f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}",
        f"- collection：{collection.name}（{collection.count()} 片段）",
        f"- 规则：负样本拒答 ≥4/6，且页面 Hit@3 下降 ≤2pt",
        f"- 建议阈值：{recommended['threshold'] if recommended else '保持关闭'}",
        "",
        "| 阈值 | 页面 H@1 | 页面 H@3 | 页面 H@5 | 关键词 H@3 | 拒答 | 平均片段 |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        t = "关闭" if row["threshold"] is None else f"{row['threshold']:.2f}"
        lines.append(
            f"| {t} | {row['file_hit'].get(1, 0) * 100:.1f}% | "
            f"{row['file_hit'].get(3, 0) * 100:.1f}% | "
            f"{row['file_hit'].get(5, 0) * 100:.1f}% | "
            f"{row['kw_hit'].get(3, 0) * 100:.1f}% | "
            f"{row['neg_refusal']}/{row['neg_total']} | {row['avg_chunks']:.2f} |"
        )
    REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  报告已写入 {REPORT_MD} 与 {REPORT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
