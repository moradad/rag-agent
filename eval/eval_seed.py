# -*- coding: utf-8 -*-
"""基于 YAML 数据集的检索评测脚本（文件级 + 关键词级双指标）。

为什么需要两套指标：
  - file-hit：Top-k 里有没有来自目标文件的片段 —— 衡量"有没有找对页面"；
  - keyword-hit / recall：片段里有没有答案关键词 —— 衡量"有没有选对片段"。
只看关键词会把"页面对、片段错"误判成完全失败，也容易在语料变化时高估或低估。

指标口径：
  file_hit@k    = 前 k 个结果中至少 1 个来自 expected_source 的 query 占比
  file_mrr      = 首个目标文件片段的排名倒数均值
  hit_rate@k    = 前 k 个结果中至少命中 1 个关键词的 query 占比
  recall@k      = 前 k 个结果覆盖的期望关键词数 / 期望关键词总数
  mrr           = 首个关键词命中片段的排名倒数均值

用法（Windows PowerShell）：
    $env:COLLECTION_NAME="fastapi_zh"; $env:PYTHONIOENCODING="utf-8"
    python eval/eval_seed.py                                  # 默认向量模式，写 seed_report.json
    python eval/eval_seed.py --collection fastapi_zh --verbose
    python eval/eval_seed.py --modes vector,hybrid,hybrid+rerank
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import yaml

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.retrieval import build_retriever  # noqa: E402
from app.retrieval.base import Retriever  # noqa: E402
from app.retrieval.vector import VectorRetriever  # noqa: E402

DEFAULT_DATASET = Path(__file__).resolve().parent / "datasets" / "seed.yaml"
REPORT_PATH = Path(__file__).resolve().parent / "seed_report.json"
M4_REPORT_PATH = Path(__file__).resolve().parent / "m4_report.json"
M4_MARKDOWN_PATH = Path(__file__).resolve().parent / "m4_report.md"


def score_keywords(chunks, keywords):
    """关键词级：是否命中、召回集合、首个命中排名。"""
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


def score_file(metadatas, expected_source):
    """文件级：Top-k 是否命中 expected_source，以及首个命中的排名。"""
    if not expected_source:
        return False, None
    for rank, meta in enumerate(metadatas, start=1):
        path = (meta or {}).get("source_path") or (meta or {}).get("source") or ""
        path = str(path).replace("\\", "/")
        if path == expected_source or path.endswith("/" + expected_source):
            return True, rank
    return False, None


def evaluate(
    collection,
    cases,
    k_values,
    max_k,
    retriever: Retriever | None = None,
):
    """一次查询缓存 documents/metadatas，按不同 k 复用。"""
    active = retriever or VectorRetriever(collection)
    cache = {}
    per_case = []
    for case in cases:
        question = case["question"]
        results = active.retrieve(question, max_k)
        docs = [result.text for result in results]
        metas = [result.metadata for result in results]
        cache[question] = (docs, metas)

        kw_hit, recalled, kw_rank = score_keywords(docs, case["keywords"])
        file_hit, file_rank = score_file(metas, case.get("expected_source"))
        top1_meta = metas[0] if metas else {}
        per_case.append(
            {
                "id": case["id"],
                "question": question,
                "expected": case["keywords"],
                "expected_source": case.get("expected_source"),
                "recalled": sorted(recalled),
                "hit": kw_hit,
                "first_rank": kw_rank,
                "file_hit": file_hit,
                "file_rank": file_rank,
                "top1_source": (top1_meta or {}).get("source_path"),
                "top1": (docs[0][:120].replace("\n", " ") if docs else ""),
            }
        )

    metrics = []
    for k in k_values:
        kw_hits, recalls, kw_rrs = [], [], []
        file_hits, file_rrs = [], []
        for case in cases:
            docs, metas = cache[case["question"]]
            kw_hit, recalled, kw_rank = score_keywords(docs[:k], case["keywords"])
            kw_hits.append(1.0 if kw_hit else 0.0)
            recalls.append(len(recalled) / len(case["keywords"]))
            kw_rrs.append(1.0 / kw_rank if kw_rank else 0.0)

            file_hit, file_rank = score_file(metas[:k], case.get("expected_source"))
            file_hits.append(1.0 if file_hit else 0.0)
            file_rrs.append(1.0 / file_rank if file_rank else 0.0)

        metrics.append(
            {
                "k": k,
                "file_hit_rate": sum(file_hits) / len(file_hits),
                "file_mrr": sum(file_rrs) / len(file_rrs),
                "hit_rate": sum(kw_hits) / len(kw_hits),
                "recall": sum(recalls) / len(recalls),
                "mrr": sum(kw_rrs) / len(kw_rrs),
            }
        )
    return metrics, per_case


def random_baseline(collection, cases, k, seed=42):
    """随机检索基线：关键词与文件级都算，避免只对比一个口径。"""
    payload = collection.get(include=["documents", "metadatas"])
    all_docs = payload.get("documents") or []
    all_metas = payload.get("metadatas") or []
    if not all_docs:
        return None
    rng = random.Random(seed)
    kw_hits, recalls, file_hits = [], [], []
    for case in cases:
        idx = rng.sample(range(len(all_docs)), min(k, len(all_docs)))
        docs = [all_docs[i] for i in idx]
        metas = [all_metas[i] for i in idx]
        kw_hit, recalled, _ = score_keywords(docs, case["keywords"])
        kw_hits.append(1.0 if kw_hit else 0.0)
        recalls.append(len(recalled) / len(case["keywords"]))
        file_hit, _ = score_file(metas, case.get("expected_source"))
        file_hits.append(1.0 if file_hit else 0.0)
    return {
        "k": k,
        "file_hit_rate": sum(file_hits) / len(file_hits),
        "hit_rate": sum(kw_hits) / len(kw_hits),
        "recall": sum(recalls) / len(recalls),
    }


def probe_negatives(collection, negatives, retriever: Retriever | None = None):
    """负样本只记录 Top1 距离与片段，不做通过/失败判定。"""
    active = retriever or VectorRetriever(collection)
    rows = []
    for case in negatives:
        results = active.retrieve(case["question"], 1)
        top = results[0] if results else None
        distance = (top.metadata or {}).get("distance") if top else None
        rows.append(
            {
                "id": case["id"],
                "question": case["question"],
                "top1_distance": float(distance) if isinstance(distance, (int, float)) else None,
                "top1": (top.text[:120].replace("\n", " ") if top else ""),
                "expect": case.get("expect", "未收录"),
            }
        )
    return rows


def parse_mode_spec(spec: str, rerank_flag: bool = False, rewrite_flag: bool = False):
    """把 vector / hybrid+rerank / hybrid_rerank_rewrite 统一解析成配置。"""
    normalized = spec.lower().replace("_", "+").replace(",", "+").replace("-", "+")
    parts = [part.strip() for part in normalized.split("+") if part.strip()]
    base = parts[0] if parts and parts[0] in {"vector", "hybrid"} else "vector"
    rerank = rerank_flag or "rerank" in parts
    rewrite = rewrite_flag or "rewrite" in parts
    label = base + ("+rerank" if rerank else "") + ("+rewrite" if rewrite else "")
    return {"base": base, "rerank": rerank, "rewrite": rewrite, "label": label}


def metric_at(metrics, k: int, name: str) -> float:
    for row in metrics:
        if row["k"] == k:
            return float(row[name])
    return 0.0


def fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def write_m4_markdown(report: dict, path: Path) -> None:
    """输出可贴进博客/面试材料的 M4 对比结论。"""
    modes = report.get("modes") or []
    lines = [
        "# M4 检索优化对比报告",
        "",
        f"生成时间：{report.get('generated_at', '-')}",
        "",
        f"- 数据集：{report.get('dataset', '-')}（{report.get('test_set_size', 0)} 条正样本）",
        f"- collection：{report.get('collection', '-')}（{report.get('chunk_count', 0)} 片段）",
        "- 历史 `seed_report.json` 保持不变；本报告是独立实验口径。",
        "",
        "## 多模式对比",
        "",
        "| 模式 | 页面 Top-1 | 页面 Top-3 | 页面 Top-5 | 关键词 Top-1 | 关键词 Top-5 | 关键词 MRR@5 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in modes:
        metrics = item["metrics"]
        lines.append(
            "| {label} | {f1} | {f3} | {f5} | {k1} | {k5} | {mrr:.3f} |".format(
                label=item["label"],
                f1=fmt_pct(metric_at(metrics, 1, "file_hit_rate")),
                f3=fmt_pct(metric_at(metrics, 3, "file_hit_rate")),
                f5=fmt_pct(metric_at(metrics, 5, "file_hit_rate")),
                k1=fmt_pct(metric_at(metrics, 1, "hit_rate")),
                k5=fmt_pct(metric_at(metrics, 5, "hit_rate")),
                mrr=metric_at(metrics, 5, "mrr"),
            )
        )

    lines.extend(["", "## 结论", ""])
    if modes:
        best_file = max(
            modes,
            key=lambda item: metric_at(item["metrics"], 1, "file_hit_rate"),
        )
        best_kw = max(modes, key=lambda item: metric_at(item["metrics"], 1, "hit_rate"))
        lines.append(
            f"- 页面 Top-1 最佳：`{best_file['label']}`，{fmt_pct(metric_at(best_file['metrics'], 1, 'file_hit_rate'))}。"
        )
        lines.append(
            f"- 关键词 Top-1 最佳：`{best_kw['label']}`，{fmt_pct(metric_at(best_kw['metrics'], 1, 'hit_rate'))}。"
        )
        gate = metric_at(best_file["metrics"], 1, "file_hit_rate") >= 0.70
        lines.append(f"- Gate 1（页面 Top-1 ≥70%）：{'通过' if gate else '未通过'}。")
    vector_mode = next((item for item in modes if item["label"] == "vector"), None)
    if vector_mode:
        lines.append(
            "- 与默认向量模式相比，只有能同时改善页面 Top-1 与关键词 Top-1 的模式才建议设为默认。"
        )
    lines.extend(
        [
            "",
            "## 口径说明",
            "",
            "- v0.1/v0.2 是历史基线，题源和难度不同，不能与本报告绝对值直接比较。",
            "- rerank 需要本地 CrossEncoder 模型；加载失败时自动降级为融合结果，指标不变代表降级路径验证，而非重排收益。",
            "- 查询改写默认关闭，未纳入全量基线；启用后需单独记录额外耗时与成本。",
            "- 负样本只记录 Top1 距离/片段，不在此报告中做拒答通过判定。",
            "- 真实问题请写入 `eval/real_questions.jsonl`，逐步替换种子题后再做最终验收。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="RAG 检索评测（文件级 + 关键词级）")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="评测集 YAML 路径")
    parser.add_argument("--collection", default=None, help="覆盖 COLLECTION_NAME 环境变量")
    parser.add_argument("--verbose", action="store_true", help="打印逐条结果")
    parser.add_argument("--mode", default=None, help="单个检索模式，如 vector / hybrid+rerank")
    parser.add_argument("--modes", default=None, help="逗号分隔的多模式对比，如 vector,hybrid,hybrid+rerank")
    parser.add_argument("--rerank", action="store_true", help="对所有模式强制启用 rerank")
    parser.add_argument("--rewrite", action="store_true", help="对所有模式强制启用查询改写")
    parser.add_argument("--rrf-k", type=int, default=None, help="覆盖 RRF 常数")
    parser.add_argument("--candidate-size", type=int, default=None, help="覆盖候选集大小")
    parser.add_argument("--report", default=None, help="自定义 JSON 报告路径")
    args = parser.parse_args()

    # 必须在 import embedding_utils 之前设置，否则模块级常量已固化
    if args.collection:
        os.environ["COLLECTION_NAME"] = args.collection

    from embedding_utils import EMBEDDING_MODEL, get_collection

    dataset_path = Path(args.dataset)
    dataset = yaml.safe_load(dataset_path.read_text(encoding="utf-8"))
    cases = dataset.get("cases") or []
    negatives = dataset.get("negatives") or []
    k_values = dataset.get("k_values") or [1, 3, 5]
    if not cases:
        print(f"❌ 评测集为空：{dataset_path}")
        sys.exit(1)
    max_k = max(k_values)

    explicit_experiment = bool(args.mode or args.modes or args.rerank or args.rewrite or args.report)
    if args.modes:
        specs = [parse_mode_spec(part, args.rerank, args.rewrite) for part in args.modes.split(",") if part.strip()]
    elif args.mode:
        specs = [parse_mode_spec(args.mode, args.rerank, args.rewrite)]
    else:
        specs = [parse_mode_spec("vector", args.rerank, args.rewrite)]

    report_path = Path(args.report) if args.report else (M4_REPORT_PATH if explicit_experiment else REPORT_PATH)

    collection = get_collection()
    total = collection.count()
    meta = dict(collection.metadata or {})

    print("=" * 78)
    print("  RAG 检索评测（文件级 + 关键词级）")
    print("=" * 78)
    print(f"  数据集        : {dataset.get('name', dataset_path.stem)}")
    print(f"  collection    : {collection.name}")
    print(f"  文档 / 片段    : {meta.get('doc_count', '未知')} / {total}")
    print(f"  嵌入模型      : {EMBEDDING_MODEL}")
    print(f"  建库时间      : {meta.get('built_at', '未知')}")
    print(f"  测试用例      : {len(cases)} 条正样本 / {len(negatives)} 条负样本")
    print(f"  检索模式      : {', '.join(spec['label'] for spec in specs)}")

    missing_source = [c["id"] for c in cases if not c.get("expected_source")]
    if missing_source:
        print(f"  ⚠️ 缺少 expected_source 的用例：{', '.join(missing_source)}（将不计入文件级指标）")

    expected_chunks = (dataset.get("corpus") or {}).get("chunk_count")
    if expected_chunks and int(expected_chunks) != total:
        print(f"  ⚠️ 片段数不一致：YAML 记录 {expected_chunks}，当前库 {total}")

    baseline = random_baseline(collection, cases, max_k)
    if baseline:
        print(
            f"  随机基线(Top{baseline['k']}): 页面 Hit={baseline['file_hit_rate'] * 100:.1f}%"
            f" | 关键词 Hit={baseline['hit_rate'] * 100:.1f}%"
            f"  Recall={baseline['recall'] * 100:.1f}%"
        )

    mode_reports = []
    for spec in specs:
        print("-" * 78)
        print(f"  模式：{spec['label']}")
        retriever = build_retriever(
            collection,
            mode=spec["base"],
            rerank=spec["rerank"],
            rewrite=spec["rewrite"],
            rrf_k=args.rrf_k,
            candidate_size=args.candidate_size,
        )
        metrics, per_case = evaluate(collection, cases, k_values, max_k, retriever=retriever)
        for row in metrics:
            print(
                f"  TopK={row['k']:<2} | 页面 Hit={row['file_hit_rate'] * 100:5.1f}%"
                f"  MRR={row['file_mrr']:.3f}"
                f" | 关键词 Hit={row['hit_rate'] * 100:5.1f}%"
                f"  Recall={row['recall'] * 100:5.1f}%  MRR={row['mrr']:.3f}"
            )

        missed = [row for row in per_case if not row["hit"]]
        if missed:
            print(f"  ⚠️ 关键词未命中 {len(missed)} 条：")
            for row in missed[:10]:
                reason = "页面错" if not row["file_hit"] else "片段错"
                print(f"     [{row['id']}]（{reason}）{row['question']}")
            if len(missed) > 10:
                print(f"     ... 其余 {len(missed) - 10} 条见报告")
        else:
            print("  ✅ 全部用例在 Top-k 内命中关键词")

        if args.verbose:
            print("  逐条结果：")
            for row in per_case:
                print(
                    f"     [{row['id']}] file_rank={row['file_rank'] or '-'}"
                    f" kw_rank={row['first_rank'] or '-'}  {row['question']}"
                )

        neg_rows = probe_negatives(collection, negatives, retriever=retriever)
        for row in neg_rows:
            dist = row["top1_distance"]
            dist_text = f"{dist:.4f}" if isinstance(dist, float) else "未知"
            print(f"     [{row['id']}] distance={dist_text}  {row['question']}")

        mode_reports.append(
            {
                "mode": spec["base"],
                "rerank": spec["rerank"],
                "rewrite": spec["rewrite"],
                "label": spec["label"],
                "metrics": metrics,
                "missed_cases": missed,
                "negatives": neg_rows,
                "per_case": per_case if args.verbose else None,
            }
        )

    print("=" * 78)

    common_report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": dataset.get("name", dataset_path.stem),
        "collection": collection.name,
        "doc_count": meta.get("doc_count"),
        "chunk_count": total,
        "embedding_model": EMBEDDING_MODEL,
        "built_at": meta.get("built_at"),
        "test_set_size": len(cases),
        "negative_size": len(negatives),
        "random_baseline": baseline,
        "rrf_k": args.rrf_k,
        "candidate_size": args.candidate_size,
    }

    if not explicit_experiment and len(mode_reports) == 1:
        single = mode_reports[0]
        report = {
            **common_report,
            "retrieval_mode": single["label"],
            "metrics": single["metrics"],
            "missed_cases": single["missed_cases"],
            "negatives": single["negatives"],
            "per_case": single["per_case"],
        }
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  📄 报告已写入 {report_path}")
        return

    best_file = max(mode_reports, key=lambda item: metric_at(item["metrics"], 1, "file_hit_rate"))
    best_kw = max(mode_reports, key=lambda item: metric_at(item["metrics"], 1, "hit_rate"))
    report = {
        **common_report,
        "report_type": "m4_multimode",
        "modes": mode_reports,
        "summary": {
            "best_file_hit_top1": {
                "mode": best_file["label"],
                "value": metric_at(best_file["metrics"], 1, "file_hit_rate"),
            },
            "best_keyword_hit_top1": {
                "mode": best_kw["label"],
                "value": metric_at(best_kw["metrics"], 1, "hit_rate"),
            },
            "gate1_top1_file_hit_passed": metric_at(best_file["metrics"], 1, "file_hit_rate") >= 0.70,
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path = report_path.with_suffix(".md")
    write_m4_markdown(report, markdown_path)
    print(f"  📄 JSON 报告已写入 {report_path}")
    print(f"  📄 Markdown 报告已写入 {markdown_path}")


if __name__ == "__main__":
    main()
