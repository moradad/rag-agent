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
DEFAULT_DOC = "./Data_base/fastapi-zh"

MAX_CHUNK_CHARS = 300          # 单片段最大字符数（默认值，可用 --chunk-size 覆盖）
MIN_CHUNK_CHARS = 40           # 短于此长度的片段直接丢弃
SUPPORTED_EXTS = (".txt", ".md", ".markdown", ".mdx", ".pdf")
EXCLUDE_PREFIX = ("_",)        # 下划线开头多为仓库内部/翻译测试文件（如 _llm-test.md），非正文
NOISE_KEYWORDS = ("回到顶部", "go to top", "阅读目录", "原文链接", "Content)")

# Markdown 预处理：技术文档仓库里的 YAML frontmatter、代码块、徽章、VitePress 容器标记
# 对语义检索都是噪声 —— 它们会把片段向量拉向"代码/元信息"而不是"概念解释"。
MD_FRONTMATTER = re.compile(r"\A\ufeff?---\s*\n.*?\n---\s*\n", re.S)
MD_FENCE = re.compile(r"^[ \t]*(```|~~~).*?^[ \t]*\1[^\n]*$", re.S | re.M)
MD_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
MD_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
MD_REF_DEF = re.compile(r"^\s*\[[^\]]+\]:\s*\S+.*$", re.M)
MD_CONTAINER = re.compile(r"^\s*:::{1,3}.*$", re.M)
MD_BADGE_LINE = re.compile(r"^\s*(\[!\[|<img|<a\b).*$", re.M)
MD_EMPHASIS = re.compile(r"(\*\*|__)(.+?)\1", re.S)
MD_ITALIC = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")
MD_ANCHOR = re.compile(r"\s*\{\s*#[^}]*\}")      # ## 标题 { #anchor } 里的锚点
MD_INCLUDE = re.compile(r"^\s*///.*$", re.M)      # FastAPI 文档的 /// 包含指令
MD_SRC_REF = re.compile(r"\{\s*[^}]*?\.(?:py|md|yml|yaml|json|toml|css|js|html)\b[^}]*\}")  # 代码样例引用 { path.py ln[1:9] }
MD_INLINE_CODE = re.compile(r"`([^`\n]+)`")
MD_HTML_TAG = re.compile(r"</?[A-Za-z][^>]*>")
MD_HR = re.compile(r"^\s*([-*_]\s*){3,}$", re.M)

# 一级标题：中文数字顿号（一、）或阿拉伯数字加点（1.）
SECTION_PATTERN = re.compile(r"^(?:[一二三四五六七八九十]+、|\d+\.\s*)")

# --keep-code 时单个代码块保留的最大字符数
CODE_COMPACT_LIMIT = 200


def _compact_code_block(match: re.Match) -> str:
    """把 fenced code 压成一行可检索文本（--keep-code 时使用）。

    API 文档里的关键标识符（CORSMiddleware / APIRouter / response_model）
    几乎只出现在代码块中，整块丢弃会让"怎么写 / 怎么配"类问题永远检索不到。
    这里只保留标识符与关键调用，丢弃空行、注释与围栏本身，避免引入大段代码噪声。
    """
    lines = []
    for line in match.group(0).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("```", "~~~")):
            continue
        if stripped.startswith(("#", "//")):
            continue
        lines.append(re.sub(r"\s+", " ", stripped))
    code = " ".join(lines).strip()
    if not code:
        return "\n"
    if len(code) > CODE_COMPACT_LIMIT:
        code = code[:CODE_COMPACT_LIMIT].rstrip() + "…"
    return f"\n代码示例：{code}\n"


# ---------- 1. 文档加载 ----------
def clean_markdown(text: str, keep_code: bool = False) -> str:
    """把 markdown 源文件压成适合语义检索的纯文本。

    处理顺序有讲究：frontmatter / 代码块必须在去掉 HTML 注释之前处理，
    否则代码块里的 <!-- --> 会把跨块的注释匹配撑开，吃掉正文。

    keep_code=False（默认）：代码块整体丢弃，适合《边车模式》这类偏概念的文章；
    keep_code=True：代码块压成一行标识符文本，适合 API 文档（代码本身就是答案）。
    """
    text = MD_FRONTMATTER.sub("", text)
    if keep_code:
        text = MD_FENCE.sub(_compact_code_block, text)
    else:
        text = MD_FENCE.sub("\n", text)      # 代码块整体丢弃（内容多为示例代码，非概念描述）
    text = MD_HTML_COMMENT.sub("", text)
    text = MD_BADGE_LINE.sub("", text)       # 徽章 / 图片链接行
    text = MD_IMAGE.sub("", text)
    text = MD_LINK.sub(r"\1", text)          # 保留链接文字，去掉 URL
    text = MD_REF_DEF.sub("", text)
    text = MD_CONTAINER.sub("", text)        # VitePress ::: tip 之类的容器标记
    text = MD_ANCHOR.sub("", text)           # 标题锚点 { #xxx }
    text = MD_SRC_REF.sub("", text)          # 代码样例引用 { ../xxx.py ln[1:9] }
    text = MD_INCLUDE.sub("", text)          # /// 包含指令
    text = MD_EMPHASIS.sub(r"\2", text)     # 去掉 **加粗** / __加粗__ 标记，保留文字
    text = MD_ITALIC.sub(r"\1", text)       # 去掉 *斜体* 标记
    text = MD_INLINE_CODE.sub(r"\1", text)   # 去掉行内代码的反引号
    text = MD_HR.sub("", text)
    text = MD_HTML_TAG.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text)


def load_text(file_path: str, keep_code: bool = False) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext in (".txt", ".md", ".markdown"):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        return clean_markdown(text, keep_code=keep_code) if ext in (".md", ".markdown", ".mdx") else text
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


def load_documents(path: str, keep_code: bool = False):
    """加载一个文件或整个目录，返回 (文档列表, 被跳过的文件列表)。

    内容哈希去重：Data_base 里同时存在同一篇文章的多个副本时，
    重复片段会同时挤进 Top-k，稀释真正有区分度的召回结果。
    keep_code：是否保留代码块中的标识符（API 文档建议开启）。
    """
    docs, skipped = [], []
    seen_hash = {}
    # 相对路径的根：目录取其本身，单文件取所在目录。
    # 用于 source_path（如 tutorial/security/first-steps.md），解决 basename 重名问题。
    root = os.path.abspath(path if os.path.isdir(path) else os.path.dirname(path))

    for file_path in iter_files(path):
        if os.path.basename(file_path).startswith(EXCLUDE_PREFIX):
            skipped.append((file_path, "以下划线开头的内部/测试文件"))
            continue
        try:
            text = load_text(file_path, keep_code=keep_code)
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
        rel_path = os.path.relpath(file_path, root).replace("\\", "/")
        docs.append(
            {
                "source": os.path.basename(file_path),
                "source_path": rel_path,
                "path": file_path,
                "text": text,
            }
        )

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
    """按标题切分为 [(标题, 正文), ...]。

    同时支持两类标题：
      - 中文编号标题「一、xxx」「1. xxx」（适合网文/教程类 txt）
      - Markdown 标题「## xxx」（技术文档仓库里的 md 全部用这种）
    只认中文编号时，md 语料会因为找不到章节头而被整篇丢弃 —— 这是接 md 语料必踩的坑。

    原文开头的"目录区"会被切成若干只有标题、没有正文的条目，
    这些条目在 chunk_section 中因正文为空而返回空列表，天然被过滤。
    """
    lines = text.split("\n")
    sections, cur_title, cur_body = [], None, []

    for line in lines:
        stripped = line.strip()
        is_md_heading = re.match(r"^#{1,6}\s+\S", stripped) is not None
        is_num_heading = SECTION_PATTERN.match(stripped) is not None and len(stripped) < 40

        if is_md_heading or is_num_heading:
            if cur_title is not None:
                sections.append((cur_title, "\n".join(cur_body).strip()))
            cur_title = re.sub(r"^#{1,6}\s+", "", stripped).strip()
            cur_body = []
        else:
            cur_body.append(line)

    if cur_title is not None:
        sections.append((cur_title, "\n".join(cur_body).strip()))
    return sections


# ---------- 4. 句子级细切分 ----------
def _hard_split(text: str, max_chars: int):
    """按字符窗口硬切超长片段。

    句子级切分的盲区：技术文档里常有整段没有句号的内容（列表、参数表、表格化文本），
    只按 [。！？；] 断句时这类"单句"会整段入库，出现远超 chunk_size 的片段，
    相似度会被大量无关词稀释。
    """
    return [text[i:i + max_chars] for i in range(0, len(text), max_chars)]


def chunk_section(title: str, body: str, max_chars: int = MAX_CHUNK_CHARS):
    """把章节正文按句子边界切分为不超过 max_chars 的片段。

    每个片段都带章节标题前缀，保证脱离上下文后仍可辨识主题。
    """
    if not body:
        return []

    body = re.sub(r"\s+", " ", body).strip()
    sentences = [s for s in re.split(r"(?<=[。！？；])", body) if s.strip()]
    prefix = f"{title}：" if title else ""
    # 给标题前缀留出预算，保证【最终片段长度】不超过 chunk_size，而不是正文不超、加前缀后超
    budget = max(80, max_chars - len(prefix))

    if len(sentences) <= 1 or len(body) <= budget:
        raw_chunks = [body]
    else:
        raw_chunks, buf = [], ""
        for sent in sentences:
            if len(buf) + len(sent) > budget and buf:
                # 单句本身已超长（无标点的长列表/表格），先硬切再续接
                if len(sent) > budget:
                    raw_chunks.append(buf.strip())
                    raw_chunks.extend(_hard_split(sent.strip(), budget))
                    buf = ""
                else:
                    raw_chunks.append(buf.strip())
                    buf = sent
            else:
                buf += sent
        if buf.strip():
            raw_chunks.append(buf.strip())

    # 兜底：任何分支产出的超长片段（多见于无标点的整段列表）都硬切成窗口
    normalized = []
    for c in raw_chunks:
        normalized.extend(_hard_split(c, budget) if len(c) > budget else [c])
    raw_chunks = normalized

    if not prefix:
        return raw_chunks
    # 首片段带完整标题，其余带括号标题，保留主题上下文
    return [f"{prefix}{c}" if i == 0 else f"（{title}）{c}" for i, c in enumerate(raw_chunks)]


# ---------- 5. 组装 ----------
def build_chunks(text: str, max_chars: int = MAX_CHUNK_CHARS, min_chars: int = MIN_CHUNK_CHARS,
                 fallback_title: str = ""):
    """切分为片段列表。

    fallback_title：整篇都没有可识别标题时的兜底（通常是文件名），
    用于保证"无标题文档"也能入库，而不是静默丢成 0 个片段。
    """
    sections = split_sections(text)
    if not sections or not any(body.strip() for _t, body in sections):
        sections = [(fallback_title, text)]

    chunks = []
    for title, body in sections:
        chunks.extend(chunk_section(title, body, max_chars))
    return [c for c in chunks if len(c) >= min_chars]


def build_corpus(docs, max_chars: int, min_chars: int):
    """把多篇文档切成带来源元数据的片段列表。"""
    chunks, metas = [], []
    for doc in docs:
        doc_title = os.path.splitext(doc["source"])[0]
        doc_chunks = build_chunks(clean_text(doc["text"]), max_chars, min_chars, doc_title)
        for idx, chunk in enumerate(doc_chunks):
            chunks.append(chunk)
            metas.append(
                {
                    "source": doc["source"],
                    "source_path": doc.get("source_path", doc["source"]),
                    "chunk_index": idx,
                }
            )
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
    parser.add_argument("--keep-code", action="store_true",
                        help="保留代码块中的标识符（API 文档建议开启；默认关闭）")
    args = parser.parse_args()

    if not os.path.exists(args.path):
        print(f"❌ 找不到路径: {args.path}")
        sys.exit(1)

    docs, skipped = load_documents(args.path, keep_code=args.keep_code)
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
        "keep_code": args.keep_code,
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
