"""RAG 问答 - 命令行版本（单轮检索问答）

与 agent_langgraph.py 共用同一套 ChromaDB 向量库，
作为无 Web 界面时的快速问答入口。
"""

import os

# 优先使用本地缓存的模型，避免每次启动联网去 HuggingFace 校验
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ---------- 配置 ----------
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("未检测到 DEEPSEEK_API_KEY，请在 .env 文件中配置")

client_openai = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com/v1")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_pure_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rag_demo")

# 使用与 retriever_pure.py 相同的真实语义嵌入
embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
client_chroma = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client_chroma.get_collection(COLLECTION_NAME, embedding_function=embedding_fn)


def search_context(query, k=3):
    results = collection.query(query_texts=[query], n_results=k)
    return results["documents"][0]


def ask_rag(question):
    chunks = search_context(question)
    context = "\n\n---\n\n".join(chunks)
    response = client_openai.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": "你是一个严谨的问答助手。请仅根据下方提供的【参考文档】来回答问题。如果文档中没有相关信息，请直接说'未找到相关答案'，不要编造。",
            },
            {"role": "user", "content": f"【参考文档】\n{context}\n\n【我的问题】\n{question}"},
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    test_q = "什么是RAG？"
    print(f"👤 问题: {test_q}")
    print("🤖 答案:", ask_rag(test_q))

    print("\n" + "=" * 50)
    test_q2 = "大语言模型是什么？"
    print(f"👤 问题: {test_q2}")
    print("🤖 答案:", ask_rag(test_q2))
