import os
import re

# 优先使用本地缓存的模型，避免每次启动联网去 HuggingFace 校验
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import chromadb
from chromadb.api.types import EmbeddingFunction, Documents
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# ------------------ 使用轻量级本地模型（无需网络，80MB） ------------------
embedding_fn = SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

# ------------------ 1. 智能文档加载器 ------------------
file_path = "./Data_base/边车模式.txt"

if not os.path.exists(file_path):
    print(f"❌ 找不到文件: {file_path}")
    exit(1)

file_ext = os.path.splitext(file_path)[1].lower()
text = ""
if file_ext == ".txt":
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    print("📄 检测到 TXT 文件，使用文本读取器")
elif file_ext == ".pdf":
    from pypdf import PdfReader
    reader = PdfReader(file_path)
    for page in reader.pages:
        text += page.extract_text()
    print("📄 检测到 PDF 文件，使用 PDF 解析器")
else:
    print(f"❌ 暂不支持的文件格式: {file_ext}")
    exit(1)

print(f"✅ 读取原始文本，长度 {len(text)} 字符")

# ------------------ 2. 章节聚合切分（与之前相同） ------------------
lines = text.split('\n')
section_indices = []

for idx, line in enumerate(lines):
    stripped = line.strip()
    if re.match(r'^[一二三四五六七八九十]、', stripped) or re.match(r'^\d+\.\s*', stripped):
        section_indices.append(idx)

if not section_indices:
    print("⚠️ 未检测到一级标题，使用默认逐句切分")
    raw_lines = text.split('\n')
    merged_lines = []
    i = 0
    while i < len(raw_lines):
        line = raw_lines[i].strip()
        if not line:
            i += 1
            continue
        if (line.endswith('：') or line.endswith(':')) and i + 1 < len(raw_lines):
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
            sentences = re.split(r'(?<=[。！？])', line)
            for sent in sentences:
                if sent.strip():
                    chunks.append(sent.strip())
else:
    section_indices.append(len(lines))
    chunks = []
    for i in range(len(section_indices) - 1):
        start = section_indices[i]
        end = section_indices[i+1]
        section_text = "\n".join(lines[start:end]).strip()
        if section_text:
            print(f"章节 {i+1}: {section_text[:300]}...")
            if len(section_text) > 2000:
                sub_sentences = re.split(r'(?<=[。！？])', section_text)
                for sub in sub_sentences:
                    if sub.strip():
                        chunks.append(sub.strip())
            else:
                chunks.append(section_text)

print(f"✅ 切分为 {len(chunks)} 个片段")
for i, chunk in enumerate(chunks[:5]):
    print(f"第{i+1}个片段（前200字）：\n{chunk[:200]}\n---")

# ------------------ 3. 初始化 Chroma 客户端（使用 SentenceTransformer） ------------------
client = chromadb.PersistentClient(path="./chroma_pure_db")

existing_collections = client.list_collections()
if "rag_demo" in [col.name for col in existing_collections]:
    client.delete_collection("rag_demo")

collection = client.create_collection(
    name="rag_demo",
    embedding_function=embedding_fn
)

# ------------------ 4. 添加文档 ------------------
ids = [str(i) for i in range(len(chunks))]
collection.add(
    documents=chunks,
    ids=ids
)
print(f"✅ 已存入 {len(chunks)} 个文档到 Chroma (使用 all-MiniLM-L6-v2)")

# ------------------ 5. 检索测试 ------------------
query = "边车模式的注意事项有哪些？"
results = collection.query(
    query_texts=[query],
    n_results=2
)

print("\n🔍 检索结果（真实语义嵌入）：")
if results['documents'] and results['documents'][0]:
    for i, (doc, dist) in enumerate(zip(results['documents'][0], results['distances'][0])):
        print(f"\n--- 片段 {i+1} (距离: {dist:.4f}) ---")
        print(doc)
else:
    print("未检索到任何结果")