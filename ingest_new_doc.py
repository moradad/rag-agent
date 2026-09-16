"""增量入库脚本：向已有向量库添加新文档。

与 retriever_pure.py 使用相同的 embedding 函数与切分逻辑，
支持向已有集合增量添加文档（生成不重复的 ID）。
"""

import os
import re
import sys
import time

# 优先使用本地缓存的模型，避免每次启动联网去 HuggingFace 校验
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# ---------- 配置 ----------
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHROMA_PATH = "./chroma_pure_db"
COLLECTION_NAME = "rag_demo"

# 使用与 retriever_pure.py 相同的真实语义嵌入
embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)

client = chromadb.PersistentClient(path=CHROMA_PATH)
try:
    collection = client.get_collection(COLLECTION_NAME, embedding_function=embedding_fn)
    print("✅ 连接到已有集合，准备增量添加...")
except Exception:
    collection = client.create_collection(COLLECTION_NAME, embedding_function=embedding_fn)
    print("🆕 集合不存在，已新建。")


def chunk_text(text: str):
    """复用 retriever_pure.py 的切分逻辑：标题行与代码行聚合，正文按句切分。"""
    raw_lines = text.split("\n")
    merged_lines = []
    i = 0
    while i < len(raw_lines):
        line = raw_lines[i].strip()
        if not line:
            i += 1
            continue
        if (line.endswith("：") or line.endswith(":")) and i + 1 < len(raw_lines):
            next_line = raw_lines[i + 1].strip()
            if any(next_line.startswith(kw) for kw in ["python", "pip", "conda", "git", "http", "import"]):
                line = line + next_line
                i += 1
        merged_lines.append(line)
        i += 1

    chunks = []
    for line in merged_lines:
        if any(kw in line for kw in ["pip ", "import ", "http", "=", "-m ", "conda"]):
            chunks.append(line)
        else:
            for sent in re.split(r"(?<=[。！？])", line):
                if sent.strip():
                    chunks.append(sent.strip())
    return chunks


def main(file_path: str):
    if not os.path.exists(file_path):
        print(f"❌ 文件不存在: {file_path}")
        sys.exit(1)

    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = chunk_text(text)

    # 使用时间戳 + 序号生成不重复 ID，避免覆盖已有数据
    base_id = int(time.time() * 1000)
    ids = [str(base_id + i) for i in range(len(chunks))]

    collection.add(documents=chunks, ids=ids)
    print(f"✅ 增量添加成功！新增 {len(chunks)} 个片段，总片段数：{collection.count()}")


if __name__ == "__main__":
    # 用法：python ingest_new_doc.py <文件路径>
    if len(sys.argv) < 2:
        print("用法: python ingest_new_doc.py <文件路径>")
        sys.exit(1)
    main(sys.argv[1])
