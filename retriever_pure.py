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
    2. 过滤无正文的孤立标题行与过短片段（< MIN_CHUNK_CHARS）
    3. 长章节按句子边界二次切分，单片段控制在 MAX_CHUNK_CHARS 以内
    4. 每个片段保留所属章节标题前缀（contextual chunking），增强语义辨识度

用法:
    python retriever_pure.py                       # 使用默认文档建库
    python retriever_pure.py ./Data_base/xxx.txt   # 指定文档建库
"""

import os
import re
import sys

# 统一从共享模块读取 embedding 配置（保证建库 / 检索 / 评测用同一模型）
from embedding_utils import (
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    get_client,
    get_embedding_function,
)

# ---------- 配置 ----------
DEFAULT_DOC = "./Data_base/边车模式.txt"

MAX_CHUNK_CHARS = 300   # 单片段最大字符数
MIN_CHUNK_CHARS = 40    # 短于此长度的片段直接丢弃
NOISE_KEYWORDS = ("回到顶部", "go to top", "阅读目录", "原文链接", "Content)")

# 一级标题：中文数字顿号（一、）或阿拉伯数字加点（1.）
SECTION_PATTERN = re.compile(r"^(?:[一二三四五六七八九十]+、|\d+\.\s*)")


# ---------- 1. 文档加载 ----------
def load_text(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".txt":
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(file_path)
        return "".join(page.extract_text() or "" for page in reader.pages)
    raise ValueError(f"暂不支持的文件格式: {ext}")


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
def chunk_section(title: str, body: str):
    """把章节正文按句子边界切分为不超过 MAX_CHUNK_CHARS 的片段。

    每个片段都带章节标题前缀，保证脱离上下文后仍可辨识主题。
    """
    if not body:
        return []

    body = re.sub(r"\s+", " ", body).strip()
    sentences = [s for s in re.split(r"(?<=[。！？；])", body) if s.strip()]

    if len(sentences) <= 1 or len(body) <= MAX_CHUNK_CHARS:
        return [f"{title}：{body}"]

    chunks, buf = [], ""
    for sent in sentences:
        if len(buf) + len(sent) > MAX_CHUNK_CHARS and buf:
            chunks.append(buf.strip())
            buf = sent
        else:
            buf += sent
    if buf.strip():
        chunks.append(buf.strip())

    # 首片段带完整标题，其余带括号标题，保留主题上下文
    return [f"{title}：{c}" if i == 0 else f"（{title}）{c}" for i, c in enumerate(chunks)]


# ---------- 5. 组装 ----------
def build_chunks(text: str):
    chunks = []
    for title, body in split_sections(text):
        chunks.extend(chunk_section(title, body))
    return [c for c in chunks if len(c) >= MIN_CHUNK_CHARS]


# ---------- 6. 主流程 ----------
def main(file_path: str):
    if not os.path.exists(file_path):
        print(f"❌ 找不到文件: {file_path}")
        sys.exit(1)

    text = load_text(file_path)
    print(f"📄 读取文件: {file_path}（{len(text)} 字符）")

    chunks = build_chunks(clean_text(text))
    print(f"✅ 清洗 + 切分完成，得到 {len(chunks)} 个有效片段")

    # 重建集合（先删后建，保证与当前切分策略一致）
    client = get_client()
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME, embedding_function=get_embedding_function()
    )
    collection.add(documents=chunks, ids=[str(i) for i in range(len(chunks))])
    print(f"✅ 已写入向量库「{COLLECTION_NAME}」（embedding: {EMBEDDING_MODEL}）")

    for chunk in chunks[:3]:
        print(f"   · [{len(chunk):>4} 字符] {chunk[:70]}...")

    print("\n提示：运行 `python evaluate_retrieval.py` 查看检索质量指标。")


if __name__ == "__main__":
    doc = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DOC
    main(doc)
