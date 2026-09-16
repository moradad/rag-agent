"""RAG Agent 系统 - 核心 Agent 编排模块

基于 LangGraph 状态机 + DeepSeek + ChromaDB 构建的检索增强生成 Agent。

Agent 能力（对应岗位要求的 Agent 三要素）：
- Planning：意图分类 + 条件路由（retrieve / execute_code）
- Tool Use：代码执行工具（subprocess 沙箱隔离）
- Memory：MemorySaver 跨轮对话记忆 + ReAct 自我纠错（信息不足自动改写查询重检索）

数据流：
classify_intent ──┬──> retrieve ──> check_sufficiency ──┬──> generate ──> END
                  │                        │ (信息不足)  │
                  │                        └──> rewrite ─┘
                  └──> execute_code ──────────────────────┘
"""

import io
import os
import re
import subprocess
import sys
import tempfile
from typing import List, TypedDict

# 优先使用本地缓存的模型，避免每次启动联网去 HuggingFace 校验
# （all-MiniLM-L6-v2 无 adapter_config.json，联网校验会超时卡住）
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from openai import OpenAI

load_dotenv()

# ---------- 配置（密钥从环境变量读取，禁止硬编码） ----------
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("未检测到 DEEPSEEK_API_KEY，请在 .env 文件中配置")

client_openai = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com/v1")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_pure_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rag_demo")

# 与 retriever_pure.py 使用相同的 embedding 函数
embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)

client_chroma = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client_chroma.get_collection(COLLECTION_NAME, embedding_function=embedding_fn)


def search_context(query: str, k: int = 10) -> List[str]:
    """从向量库检索与查询最相关的文档片段。"""
    results = collection.query(query_texts=[query], n_results=k)
    return results["documents"][0]


# ---------- Agent 状态 ----------
class AgentState(TypedDict):
    question: str
    current_query: str
    search_count: int
    context: List[str]
    execution_result: str
    answer: str


# ---------- Planning：意图分类节点 ----------
def classify_intent(state: AgentState):
    q = state["question"].strip()
    q_lower = q.lower()

    if any(kw in q_lower for kw in ["运行", "执行", "代码", "print", "python"]):
        return {"_route": "execute_code"}

    if re.match(r"^[\d\s+\-*/().]+$", q):
        return {"_route": "execute_code"}

    if "计算" in q_lower and re.search(r"\d+", q):
        return {"_route": "execute_code"}

    return {"_route": "retrieve"}


# ---------- Tool Use：代码执行工具（subprocess 沙箱） ----------
def execute_code_node(state: AgentState):
    """在独立子进程中执行代码，带超时与临时目录隔离。

    相比 exec 裸执行的优势：
    1. 子进程隔离：崩溃 / 死循环不影响主进程
    2. 超时控制：timeout=5s 强制终止，防止拖垮 Web 服务
    3. 工作目录隔离：在临时目录运行，不污染项目目录
    """
    question = state["question"].strip()

    code_match = re.search(r"```python\n(.*?)```", question, re.DOTALL)
    if code_match:
        code = code_match.group(1)
    else:
        code_match = re.search(r"(?:运行|执行)(?:以下)?代码[：:]\s*(.*?)$", question, re.DOTALL)
        if code_match:
            code = code_match.group(1).strip()
        elif re.match(r"^[\d\s+\-*/().]+$", question):
            code = f"print({question})"
        else:
            cleaned = re.sub(r"^(运行|执行)(以下)?代码[：:]\s*", "", question)
            if any(kw in cleaned for kw in ["print", "=", "+", "-", "*", "/"]):
                code = cleaned
            else:
                return {
                    "context": ["未检测到要执行的代码，请用 ```python ... ``` 包裹代码块。"],
                    "execution_result": "未检测到代码",
                    "search_count": 0,
                }

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = os.path.join(tmpdir, "temp_script.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(code)
            proc = subprocess.run(
                [sys.executable, script_path],
                capture_output=True,
                text=True,
                timeout=5,
                cwd=tmpdir,
            )
            output = (proc.stdout or "").strip()
            if proc.returncode != 0:
                output = f"执行错误 (exit code {proc.returncode}):\n{proc.stderr.strip()}"
            elif not output:
                output = "代码执行成功，但没有输出结果。"
    except subprocess.TimeoutExpired:
        output = "执行超时（超过 5 秒），已强制终止。"
    except Exception as e:
        output = f"执行错误: {str(e)}"

    return {
        "context": [f"代码执行结果：\n{output}"],
        "execution_result": output,
        "search_count": 0,
    }


# ---------- 检索节点 ----------
def retrieve_node(state: AgentState):
    query = state.get("current_query", state["question"])
    chunks = search_context(query, k=10)
    existing = state.get("context", [])
    return {
        "context": existing + chunks,
        "search_count": state["search_count"] + 1,
    }


# ---------- ReAct 自我纠错：信息充分性检查节点 ----------
def check_sufficiency_node(state: AgentState):
    context = state.get("context", [])
    total_chars = sum(len(c) for c in context)

    # 信息充分，直接生成
    if len(context) >= 3 and total_chars > 200:
        return {"_route": "generate"}

    # 已经改写过一次查询，避免无限循环
    original_q = state["question"]
    if state.get("current_query") != original_q:
        return {"_route": "generate"}

    # 信息不足 -> 让 LLM 改写查询词，重新检索
    prompt = f"""
用户原问题：{original_q}
目前检索到的内容片段（可能不相关）：
{chr(10).join(context[:2]) if context else "无"}

请根据原问题，生成一个更具体、更可能命中目标知识库的查询词（只输出查询词，不要输出其他内容）。
"""
    response = client_openai.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    new_query = response.choices[0].message.content.strip()
    if not new_query or len(new_query) > 100:
        new_query = original_q

    return {
        "current_query": new_query,
        "_route": "retrieve",
    }


# ---------- 生成节点 ----------
def generate_node(state: AgentState):
    context = "\n\n".join(state["context"])
    response = client_openai.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {
                "role": "system",
                "content": (
                    "根据参考信息回答。如果参考信息是代码执行结果，请直接总结输出；"
                    "如果是文档片段，请基于文档回答。如果信息不足，请明确指出。"
                ),
            },
            {"role": "user", "content": f"【参考信息】\n{context}\n\n【问题】\n{state['question']}"},
        ],
        temperature=0.3,
    )
    return {"answer": response.choices[0].message.content}


# ---------- 构建 LangGraph 流程图（含 Memory checkpointer） ----------
def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("classify_intent", classify_intent)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("execute_code", execute_code_node)
    builder.add_node("check_sufficiency", check_sufficiency_node)
    builder.add_node("generate", generate_node)

    builder.set_entry_point("classify_intent")

    builder.add_conditional_edges(
        "classify_intent",
        lambda state: state.get("_route", "retrieve"),
        {"retrieve": "retrieve", "execute_code": "execute_code"},
    )

    builder.add_edge("retrieve", "check_sufficiency")

    builder.add_conditional_edges(
        "check_sufficiency",
        lambda state: state.get("_route", "generate"),
        {"retrieve": "retrieve", "generate": "generate"},
    )

    builder.add_edge("execute_code", "generate")
    builder.add_edge("generate", END)

    # Memory：跨轮对话记忆，使用 thread_id 区分不同会话
    memory = MemorySaver()
    return builder.compile(checkpointer=memory)


graph = build_graph()

# ---------- Web 界面 ----------
if __name__ == "__main__":
    import gradio as gr
    from logger_utils import log_interaction, mark_bad_case

    def chat_with_agent(question, history, request: gr.Request):
        # 用 gradio 的会话 hash 作为 thread_id，实现跨轮记忆
        thread_id = request.session_hash
        config = {"configurable": {"thread_id": thread_id}}

        result = graph.invoke(
            {
                "question": question,
                "current_query": question,
                "search_count": 0,
                "context": [],
                "execution_result": "",
                "answer": "",
            },
            config=config,
        )
        answer = result.get("answer", "无回答")

        route = "unknown"
        if result.get("context"):
            if any("代码执行结果" in c for c in result["context"]):
                route = "execute_code"
            else:
                route = "retrieve"
        else:
            route = "generate"

        log_interaction(
            {
                "question": question,
                "answer": answer,
                "route": route,
                "has_context": bool(result.get("context")),
                "context_length": len(result.get("context", [])),
                "answer_length": len(answer),
            }
        )

        if len(answer) < 20 and ("未找到" in answer or "无法" in answer or "不足" in answer):
            mark_bad_case(question, answer, route, reason="回答过短或信息不足")
        elif "错误" in answer or "失败" in answer:
            mark_bad_case(question, answer, route, reason="执行错误")

        return answer

    iface = gr.ChatInterface(
        fn=chat_with_agent,
        title="RAG Agent - 语义检索 + ReAct 自我纠错 + 跨轮记忆",
        description="基于 all-MiniLM-L6-v2 真实语义检索 + LangGraph 状态机 + MemorySaver 跨轮记忆",
    )
    iface.launch(share=False)
