"""RAG 问答 - 命令行版本（单轮检索问答）

与 agent_langgraph.py 共用同一套 ChromaDB 向量库，
作为无 Web 界面时的快速问答入口。
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

from embedding_utils import get_collection

load_dotenv()

# ---------- 配置 ----------
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("未检测到 DEEPSEEK_API_KEY，请在 .env 文件中配置")

client_openai = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com/v1")

collection = get_collection()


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
