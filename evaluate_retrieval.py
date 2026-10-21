# -*- coding: utf-8 -*-
"""RAG 检索质量评测脚本

系统性评估检索环节的效果，输出 Hit Rate@k / Recall@k / MRR / 平均耗时 等量化指标，
用于回答两个问题：
  1. 向量检索到底有没有效果？（对比"随机检索"baseline）
  2. Top-k 取多少最合适？（k 值曲线，指导工程参数选择）

同时输出未命中的"坏 Case"，形成"评测 → 定位短板 → 优化"的闭环。

用法:
    python evaluate_retrieval.py

设计说明:
- 测试集 = 人工构造的 query + 期望命中关键词（ground truth），覆盖知识库各章节
- 命中判定：检索结果片段文本包含任一期望关键词，即视为该关键词被召回
- 单次查询同时统计多个 k 值（1/3/5/10），避免重复检索带来的耗时误差
- 指标定义：
    Hit Rate@k = 前 k 个结果中至少命中 1 个关键词的 query 占比
    Recall@k   = 前 k 个结果覆盖的期望关键词数 / 该 query 的期望关键词总数
    MRR        = 第一个命中结果的排名倒数（Mean Reciprocal Rank）
"""

import json
import random
import time
from statistics import mean

from embedding_utils import EMBEDDING_MODEL, get_collection

# ---------- 配置 ----------
K_VALUES = [1, 3, 5, 10]
MAX_K = max(K_VALUES)
RANDOM_SEED = 42


# ---------- 测试集：query + 期望命中的关键词（ground truth） ----------
TEST_SET = [
    {"q": "边车模式是什么？", "keywords": ["搭档模式", "跟班模式"]},
    {"q": "边车模式的核心设计思想是什么？", "keywords": ["控制和逻辑分离"]},
    {"q": "边车模式适用于哪些场景？", "keywords": ["老应用系统", "多种语言混合"]},
    {"q": "什么情况下不适合使用边车模式？", "keywords": ["API Gateway", "HAProxy"]},
    {"q": "边车模式的进程间通讯有什么注意事项？", "keywords": ["网络远程调用", "共享内存"]},
    {"q": "边车模式涉及哪两层服务协议？", "keywords": ["内部协议", "外部协议"]},
    {"q": "边车模式为什么建议和 Docker 结合？", "keywords": ["Docker"]},
    {"q": "边车模式对应用服务有侵入性吗？", "keywords": ["侵入"]},
    {"q": "Sidecar 的生命周期是怎样的？", "keywords": ["生命周期"]},
    {"q": "在 Sidecar 里做重试操作有什么风险？", "keywords": ["幂等"]},
    {"q": "如何设计应用服务和 Sidecar 之间的上下文传递？", "keywords": ["上下文传递"]},
    {"q": "边车模式在银行老系统改造中有什么价值？", "keywords": ["COBAL"]},
    {"q": "Sidecar 能帮应用服务做哪些治理工作？", "keywords": ["服务注册", "健康检查"]},
    {"q": "使用边车模式需要付出哪些代价？", "keywords": ["延迟", "复杂度"]},
    {"q": "应该把业务逻辑写在 Sidecar 里吗？", "keywords": ["业务逻辑"]},
    {"q": "Sidecar 中实现的功能应该属于哪一层？", "keywords": ["控制面"]},
    {"q": "边车模式如何实现流控和熔断？", "keywords": ["流控熔断"]},
    {"q": "Sidecar 实例和应用实例的数量关系是什么？", "keywords": ["Sidecar 的实例"]},
    {"q": "边车模式改造老系统最大的优势是什么？", "keywords": ["低风险"]},
    {"q": "边车模式在分布式架构中解决什么问题？", "keywords": ["分布式"]},
]


# ---------- 指标计算 ----------
def score_single(chunks, keywords):
    """对单个 query 的检索结果打分。

    返回: (是否命中, 召回的关键词集合, 首个命中的排名 1-based 或 None)
    """
    recalled = set()
    first_hit_rank = None
    for rank, chunk in enumerate(chunks, start=1):
        text = chunk or ""
        for kw in keywords:
            if kw in text:
                recalled.add(kw)
                if first_hit_rank is None:
                    first_hit_rank = rank
    return bool(recalled), recalled, first_hit_rank


def evaluate_k(collection, k, queries_cache):
    """基于缓存的检索结果，计算指定 k 下的指标。"""
    hits, recalls, rrs = [], [], []
    for item in TEST_SET:
        chunks = queries_cache[item["q"]][:k]
        hit, recalled, first_rank = score_single(chunks, item["keywords"])
        hits.append(1.0 if hit else 0.0)
        recalls.append(len(recalled) / len(item["keywords"]))
        rrs.append(1.0 / first_rank if first_rank else 0.0)
    return {
        "k": k,
        "hit_rate": mean(hits),
        "recall": mean(recalls),
        "mrr": mean(rrs),
    }


def evaluate_random_baseline(collection, k):
    """随机检索 baseline：从库中随机抽 k 个片段，证明向量检索确实有效。"""
    all_docs = collection.get()["documents"]
    random.seed(RANDOM_SEED)
    hits, recalls = [], []
    for item in TEST_SET:
        chunks = random.sample(all_docs, min(k, len(all_docs)))
        hit, recalled, _ = score_single(chunks, item["keywords"])
        hits.append(1.0 if hit else 0.0)
        recalls.append(len(recalled) / len(item["keywords"]))
    return {
        "k": k,
        "hit_rate": mean(hits),
        "recall": mean(recalls),
        "mrr": 0.0,
    }


def read_db_stats(collection):
    """读取当前向量库的规模与建库参数。

    建库参数（chunk_size / doc_count 等）由 retriever_pure.py 写入 collection
    metadata，这里读出来一并落盘 —— 否则 eval_report.json 里只有一个片段数，
    换个 chunk_size 重跑后无法判断这份指标对应哪套切分。
    """
    meta = dict(collection.metadata or {})
    docs = collection.get()["documents"] or []
    lengths = [len(d or "") for d in docs]
    return {
        "doc_count": meta.get("doc_count", "未知"),
        "chunk_count": len(docs),
        "chunk_size": meta.get("chunk_size", "未知"),
        "min_chunk": meta.get("min_chunk", "未知"),
        "avg_chunk_len": round(mean(lengths), 1) if lengths else 0.0,
        "max_chunk_len": max(lengths) if lengths else 0,
        "built_at": meta.get("built_at", "未知"),
    }


def find_missed_cases(queries_cache, k):
    """找出 Top-k 未命中的 query，用于定位检索短板。"""
    missed = []
    for item in TEST_SET:
        chunks = queries_cache[item["q"]][:k]
        hit, recalled, _ = score_single(chunks, item["keywords"])
        if not hit:
            missed.append(
                {
                    "query": item["q"],
                    "expected_keywords": item["keywords"],
                    "top1_chunk": (chunks[0][:80] + "...") if chunks else "",
                }
            )
    return missed


# ---------- 报告渲染 ----------
def render_report(total_chunks, results, baseline, missed, avg_latency_ms, db_stats=None):
    lines = []
    lines.append("=" * 68)
    lines.append("  RAG 检索质量评测报告")
    lines.append("=" * 68)
    lines.append(f"  测试集规模    : {len(TEST_SET)} 个 query")
    lines.append(f"  向量库片段数  : {total_chunks}")
    if db_stats:
        lines.append(f"  知识库文档数  : {db_stats['doc_count']} 篇")
        lines.append(f"  切分粒度      : chunk_size={db_stats['chunk_size']}"
                     f" / min_chunk={db_stats['min_chunk']}")
        lines.append(f"  片段平均长度  : {db_stats['avg_chunk_len']} 字符"
                     f"（最长 {db_stats['max_chunk_len']}）")
        lines.append(f"  建库时间      : {db_stats['built_at']}")
    lines.append(f"  嵌入模型      : {EMBEDDING_MODEL}")
    lines.append(f"  单次检索耗时  : {avg_latency_ms:.1f} ms（平均）")
    lines.append("")
    lines.append("  ┌──────┬────────────┬──────────┬────────┬──────────┐")
    lines.append("  │ TopK │ Hit Rate   │ Recall   │  MRR   │  vs 随机 │")
    lines.append("  ├──────┼────────────┼──────────┼────────┼──────────┤")
    baseline_map = {b["k"]: b for b in baseline}
    for r in results:
        base = baseline_map.get(r["k"])
        lift = f"+{(r['hit_rate'] - base['hit_rate']) * 100:.1f}pt" if base else "-"
        lines.append(
            f"  │ {r['k']:>4} │ {r['hit_rate'] * 100:>9.1f}% │ {r['recall'] * 100:>7.1f}% │ {r['mrr']:>6.3f} │ {lift:>8} │"
        )
    lines.append("  └──────┴────────────┴──────────┴────────┴──────────┘")
    lines.append("")
    lines.append(f"  随机检索 baseline (Top{baseline[0]['k']}): Hit Rate {baseline[0]['hit_rate'] * 100:.1f}%"
                 f" / Recall {baseline[0]['recall'] * 100:.1f}%")
    lines.append("")

    if missed:
        lines.append(f"  ⚠️  Top{missed[0]['_k']} 未命中的 query（{len(missed)} 个）：")
        for m in missed:
            lines.append(f"     - {m['query']}  期望关键词: {m['expected_keywords']}")
    else:
        lines.append("  ✅ 全部 query 在 Top-k 内命中")

    lines.append("")
    lines.append("=" * 68)
    return "\n".join(lines)


# ---------- 主流程 ----------
def main():
    collection = get_collection()
    total_chunks = collection.count()
    db_stats = read_db_stats(collection)

    # 一次性检索到 MAX_K，缓存结果供各 k 值复用
    queries_cache = {}
    latencies = []
    for item in TEST_SET:
        t0 = time.perf_counter()
        res = collection.query(query_texts=[item["q"]], n_results=MAX_K)
        latencies.append((time.perf_counter() - t0) * 1000)
        queries_cache[item["q"]] = res["documents"][0]

    avg_latency_ms = mean(latencies)

    results = [evaluate_k(collection, k, queries_cache) for k in K_VALUES]
    baseline = [evaluate_random_baseline(collection, k) for k in [5]]
    missed = find_missed_cases(queries_cache, k=5)
    for m in missed:
        m["_k"] = 5

    report = render_report(total_chunks, results, baseline, missed, avg_latency_ms, db_stats)
    print(report)

    # 落盘评测结果，便于版本对比
    out = {
        "test_set_size": len(TEST_SET),
        "total_chunks": total_chunks,
        "chunk_size": db_stats["chunk_size"],
        "db_stats": db_stats,
        "embedding_model": EMBEDDING_MODEL,
        "avg_latency_ms": round(avg_latency_ms, 2),
        "metrics": results,
        "random_baseline": baseline,
        "missed_cases": missed,
    }
    with open("./eval_report.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("  📄 评测结果已写入 eval_report.json")


if __name__ == "__main__":
    main()
