# -*- coding: utf-8 -*-
"""文档加载 + 智能切分 + 向量库构建

【优化说明】本版切分策略由 evaluate_retrieval.py 的评测结果驱动，针对初版暴露的
问题做了修复：

  初版问题（评测数据）：
    - 向量库仅 10 个片段，其中 5 个是"一、场景引入"这类纯目录行（长度 6~37 字符）
    - Top-5 命中率仅 20%，低于随机检索 baseline 的 55%
    - 最长片段达 1142 字符，语义过于混杂，检索粒度粗

  本版改进：
    1. 过滤网页噪声（回到顶部/阅读目录/原文链接等），目录碎片不再入库
    2. 过滤无正文的孤立标题行与过短片段（< min_chunk）
    3. 长章节按句子边界二次切分，单片段控制在 chunk_size 以内
    4. 每个片段保留所属章节标题前缀（contextual chunking），增强语义辨识度

【实验说明】切分粒度已参数化（--chunk-size），用于做消融实验：同一套评测集下对比
不同粒度对 Hit Rate / MRR 的影响，避免"参数拍脑袋"。建库时会把「文档数 / 片段数 /
平均片段长度 / 切分参数」写入 collection metadata，evaluate_retrieval.py 读取后一并
落到 eval_report.json，保证每次实验的数据库状态可追溯。

  多文档入库：路径传目录时递归收集 .txt / .md / .pdf，并按内容哈希去重
  （同一篇文章重复入库会稀释召回，是最常见的隐性噪声）。

用法:
    python retriever_pure.py                            # 默认文档建库（chunk_size=300）
    python retriever_pure.py ./Data_base                # 目录递归建库
    python retriever_pure.py ./Data_base --chunk-size 200
    python retriever_pure.py ./Data_base --dry-run      # 只统计切分结果，不写向量库
"""

import argparse
import hashlib
import os
import re
import statistics
import sys
import time

# 统一从共享模块读取 embedding 配置（保证建库 / 检索 / 评测用同一模型）
from embedding_utils import (
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    get_client,
    get_embedding_function,
)

# ---------- 配置 ----------
DEFAULT_DOC = "./Data_base/边车模式.txt"

MAX_CHUNK_CHARS = 300          # 单片段最大字符数（默认值，可用 --chunk-size 覆盖）
MIN_CHUNK_CHARS = 40           # 短于此长度的片段直接丢弃
SUPPORTED_EXTS = (".txt", ".md", ".markdown", ".pdf")
NOISE_KEYWORDS = ("回到顶部", "go to top", "阅读目录", "原文链接", "Content)")

# 一级标题：中文数字顿号（一、）或阿拉伯数字加点（1.）
SECTION_PATTERN = re.compile(r"^(?:[一二三四五六七八九十]+、|\d+\.\s*)")


# ---------- 1. 文档加载 ----------
def load_text(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext in (".txt", ".md", ".markdown"):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(file_path)
        return "".join(page.extract_text() or "" for page in reader.pages)
    raise ValueError(f"暂不支持的文件格式: {ext}")


def iter_files(path: str):
    """文件路径直接返回；目录则递归收集受支持的文件（按路径排序保证可复现）。"""
    if os.path.isfile(path):
        return [path]
    files = []
    for root, _dirs, names in os.walk(path):
        for name in names:
            if os.path.splitext(name)[1].lower() in SUPPORTED_EXTS:
                files.append(os.path.join(root, name))
    return sorted(files)


def load_documents(path: str):
    """加载一个文件或整个目录，返回 (文档列表, 被跳过的文件列表)。

    内容哈希去重：Data_base 里同时存在同一篇文章的多个副本时，
    重复片段会同时挤进 Top-k，稀释真正有区分度的召回结果。
    """
    docs, skipped = [], []
    seen_hash = {}

    for file_path in iter_files(path):
        try:
            text = load_text(file_path)
        except Exception as exc:  # 单篇解析失败不应中断整批建库
            skipped.append((file_path, f"解析失败: {exc}"))
            continue

        if not text.strip():
            skipped.append((file_path, "内容为空"))
            continue

        digest = hashlib.md5(text.encode("utf-8")).hexdigest()
        if digest in seen_hash:
            skipped.append((file_path, f"内容与 {seen_hash[digest]} 重复"))
            continue

        seen_hash[digest] = os.path.basename(file_path)
        docs.append({"source": os.path.basename(file_path), "path": file_path, "text": text})

    return docs, skipped


# ---------- 2. 文本清洗 ----------
def clean_text(text: str) -> str:
    """去除网页噪声行与空白行。"""
    kept = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            continue
        if any(kw in s for kw in NOISE_KEYWORDS):
            continue
        kept.append(s)
    return "\n".join(kept)


# ---------- 3. 章节切分 ----------
def split_sections(text: str):
    """按一级标题切分为 [(标题, 正文), ...]。

    原文开头的"目录区"会被切成若干只有标题、没有正文的条目，
    这些条目在 chunk_section 中因正文为空而返回空列表，天然被过滤。
    """
    lines = text.split("\n")
    sections, cur_title, cur_body = [], None, []

    for line in lines:
        if SECTION_PATTERN.match(line) and len(line) < 40:
            if cur_title is not None:
                sections.append((cur_title, "\n".join(cur_body).strip()))
            cur_title, cur_body = line, []
        else:
            cur_body.append(line)

    if cur_title is not None:
        sections.append((cur_title, "\n".join(cur_body).strip()))
    return sections


# ---------- 4. 句子级细切分 ----------
def chunk_section(title: str, body: str, max_chars: int = MAX_CHUNK_CHARS):
    """把章节正文按句子边界切分为不超过 max_chars 的片段。

    每个片段都带章节标题前缀，保证脱离上下文后仍可辨识主题。
    """
    if not body:
        return []

    body = re.sub(r"\s+", " ", body).strip()
    sentences = [s for s in re.split(r"(?<=[。！？；])", body) if s.strip()]

    if len(sentences) <= 1 or len(body) <= max_chars:
        return [f"{title}：{body}"]

    chunks, buf = [], ""
    for sent in sentences:
        if len(buf) + len(sent) > max_chars and buf:
            chunks.append(buf.strip())
            buf = sent
        else:
            buf += sent
    if buf.strip():
        chunks.append(buf.strip())

    # 首片段带完整标题，其余带括号标题，保留主题上下文
    return [f"{title}：{c}" if i == 0 else f"（{title}）{c}" for i, c in enumerate(chunks)]


# ---------- 5. 组装 ----------
def build_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS, min_chars: int = MIN_CHUNK_CHARS):
    chunks = []
    for title, body in split_sections(text):
        chunks.extend(chunk_section(title, body, max_chars))
    return [c for c in chunks if len(c) >= min_chars]


def build_corpus(docs, max_chars: int, min_chars: int):
    """把多篇文档切成带来源元数据的片段列表。"""
    chunks, metas = [], []
    for doc in docs:
        doc_chunks = build_chunks(clean_text(doc["text"]), max_chars, min_chars)
        for idx, chunk in enumerate(doc_chunks):
            chunks.append(chunk)
            metas.append({"source": doc["source"], "chunk_index": idx})
    return chunks, metas


# ---------- 6. 统计 ----------
def corpus_stats(chunks, docs_count: int):
    lengths = [len(c) for c in chunks]
    return {
        "doc_count": docs_count,
        "chunk_count": len(chunks),
        "avg_chunk_len": round(statistics.mean(lengths), 1) if lengths else 0.0,
        "median_chunk_len": round(statistics.median(lengths), 1) if lengths else 0.0,
        "min_chunk_len": min(lengths) if lengths else 0,
        "max_chunk_len": max(lengths) if lengths else 0,
    }


# ---------- 7. 主流程 ----------
def main():
    parser = argparse.ArgumentParser(description="RAG 向量库构建（支持目录批量入库）")
    parser.add_argument("path", nargs="?", default=DEFAULT_DOC, help="文档或目录路径")
    parser.add_argument("--chunk-size", type=int, default=MAX_CHUNK_CHARS,
                        help=f"单片段最大字符数（默认 {MAX_CHUNK_CHARS}）")
    parser.add_argument("--min-chunk", type=int, default=MIN_CHUNK_CHARS,
                        help=f"短于该长度的片段丢弃（默认 {MIN_CHUNK_CHARS}）")
    parser.add_argument("--dry-run", action="store_true", help="只统计切分结果，不写向量库")
    args = parser.parse_args()

    if not os.path.exists(args.path):
        print(f"❌ 找不到路径: {args.path}")
        sys.exit(1)

    docs, skipped = load_documents(args.path)
    if not docs:
        print(f"❌ {args.path} 下没有可用文档")
        sys.exit(1)

    for file_path, reason in skipped:
        print(f"   ⚠️ 跳过 {os.path.basename(file_path)}：{reason}")

    chunks, metas = build_corpus(docs, args.chunk_size, args.min_chunk)
    stats = corpus_stats(chunks, len(docs))

    print(f"\n📄 已加载 {stats['doc_count']} 篇文档（跳过 {len(skipped)} 个文件）")
    print(f"✂️  chunk_size={args.chunk_size} / min_chunk={args.min_chunk} "
          f"→ {stats['chunk_count']} 个有效片段")
    print(f"📏 片段长度：平均 {stats['avg_chunk_len']} / 中位 {stats['median_chunk_len']} "
          f"/ 范围 {stats['min_chunk_len']}~{stats['max_chunk_len']} 字符")

    if args.dry_run:
        print("\n🔍 --dry-run 已开启，未写入向量库。")
        for chunk in chunks[:3]:
            print(f"   · [{len(chunk):>4} 字符] {chunk[:70]}...")
        return

    meta = {
        "chunk_size": args.chunk_size,
        "min_chunk": args.min_chunk,
        "doc_count": stats["doc_count"],
        "chunk_count": stats["chunk_count"],
        "avg_chunk_len": stats["avg_chunk_len"],
        "embedding_model": EMBEDDING_MODEL,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # 重建集合（先删后建，保证与当前切分策略一致）
    client = get_client()
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
        metadata=meta,
    )
    collection.add(
        documents=chunks,
        metadatas=metas,
        ids=[str(i) for i in range(len(chunks))],
    )
    print(f"\n✅ 已写入向量库「{COLLECTION_NAME}」（embedding: {EMBEDDING_MODEL}）")
    print(f"   建库参数已写入 collection metadata：{meta}")

    for chunk in chunks[:3]:
        print(f"   · [{len(chunk):>4} 字符] {chunk[:70]}...")

    print("\n提示：运行 `python evaluate_retrieval.py` 查看检索质量指标。")


if __name__ == "__main__":
    main()
