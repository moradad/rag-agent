# -*- coding: utf-8 -*-
"""多工具 ReAct Agent —— LangGraph ToolNode 标准化实现

与 agent_langgraph.py 的分工：

  | 文件 | 编排方式 | 定位 |
  |---|---|---|
  | agent_langgraph.py | 手工 StateGraph + 正则意图分类 + 条件路由 | 理解 Agent 底层原理 |
  | agent_react.py     | ToolNode + tools_condition，LLM 自主选工具 | 工程最佳实践 |

本文件采用 LangGraph 官方推荐的 ReAct 模式：把工具交给 LLM 通过 function calling
自主决策，而非人工编写路由规则。Agent 循环：

    agent ──(有 tool_calls?)──> tools ──> agent ──> ... ──> END

可用工具：
  1. search_knowledge_base — 本地知识库向量检索
  2. execute_python_code   — 沙箱执行 Python 代码（子进程 + 超时 + 临时目录隔离）
  3. calculator            — 安全数学计算（字符白名单，禁用内置函数）
  4. get_current_time      — 获取当前日期时间

安全机制（Human-in-the-loop）：
  代码执行工具会先做风险模式扫描（文件删除/写入、系统命令、网络请求）。
  命中风险时通过 LangGraph `interrupt()` 暂停图执行，等待人工确认后才继续；
  人工拒绝则中止操作。恢复方式为 `Command(resume=<答复>)`。

用法:
    python agent_react.py          # 启动 Gradio 交互界面
"""

import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime

from dotenv import load_dotenv
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

from embedding_utils import get_collection

load_dotenv()

# ---------- 配置 ----------
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("未检测到 DEEPSEEK_API_KEY，请在 .env 文件中配置")

MODEL_NAME = os.getenv("LLM_MODEL", "deepseek-chat")
CODE_TIMEOUT = 5        # 代码执行超时（秒）
MAX_CODE_CHARS = 800    # 单次执行代码长度上限

collection = get_collection()

# ---------- 工具定义 ----------


@tool
def search_knowledge_base(query: str) -> str:
    """在本地知识库中检索相关资料。

    当用户询问概念定义、技术原理、架构模式、注意事项等可能收录在知识库中的内容时，
    优先调用本工具；不要凭记忆直接作答。
    """
    results = collection.query(query_texts=[query], n_results=5)
    docs = results.get("documents", [[]])[0]
    if not docs:
        return "知识库中未检索到相关内容。"
    return "\n\n---\n\n".join(f"[片段{i + 1}] {d}" for i, d in enumerate(docs))


# ---------- 危险操作检测（Human-in-the-loop 触发条件） ----------
DANGEROUS_PATTERNS = [
    (r"\bos\.(remove|unlink|rmdir|removedirs)\b|\bshutil\.rmtree\b", "删除文件或目录"),
    (r"\bopen\s*\([^)]*['\"][wa]", "以写/追加模式打开文件"),
    (r"\bsubprocess\b|\bos\.system\b|\bos\.popen\b", "执行系统命令"),
    (r"\bsocket\b|\brequests\b|\burllib\b|\bhttpx\b", "发起网络请求"),
]

APPROVE_WORDS = {"y", "yes", "true", "ok", "确认", "是", "同意", "继续", "执行"}


def detect_risks(code: str):
    """返回代码中命中的风险类别列表；为空表示未检测到风险。"""
    return [desc for pattern, desc in DANGEROUS_PATTERNS if re.search(pattern, code)]


def is_approved(decision) -> bool:
    """判断人工审批结果是否放行。"""
    if isinstance(decision, bool):
        return decision
    return str(decision).strip().lower() in APPROVE_WORDS


@tool
def execute_python_code(code: str) -> str:
    """执行一段 Python 代码并返回其标准输出。

    适用于需要实际运行代码才能得到结果的场景（数据计算、字符串处理等）。
    代码中的 print() 输出会被返回。执行环境为独立子进程，超时 5 秒强制终止。

    注意：
    - 代码在**一次性的临时工作目录**中执行，该目录在本次执行结束后立即被清理，
      因此用相对路径创建的文件不会保留，后续提问也不要假设它还在。
    - 若代码涉及文件写入/删除、系统命令、网络请求等敏感操作，会先暂停并请求用户确认。
    """
    if len(code) > MAX_CODE_CHARS:
        return f"代码过长（超过 {MAX_CODE_CHARS} 字符），请精简后重试。"

    # Human-in-the-loop：命中风险模式则中断执行，等待人工确认后再继续
    risks = detect_risks(code)
    if risks:
        decision = interrupt(
            {
                "action": "execute_python_code",
                "risk": "、".join(risks),
                "code": code,
                "question": f"检测到潜在风险操作（{'、'.join(risks)}），是否仍要执行？",
            }
        )
        if not is_approved(decision):
            return "用户已拒绝执行该代码，操作中止。"

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            script_path = os.path.join(tmpdir, "temp_script.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(code)
            proc = subprocess.run(
                [sys.executable, script_path],
                capture_output=True,
                text=True,
                timeout=CODE_TIMEOUT,
                cwd=tmpdir,
            )
        out = (proc.stdout or "").strip()
        if proc.returncode != 0:
            return f"执行失败 (exit code {proc.returncode})：\n{proc.stderr.strip()}"
        return out or "执行成功，但没有任何输出。"
    except subprocess.TimeoutExpired:
        return f"执行超时（超过 {CODE_TIMEOUT} 秒），已强制终止。"
    except Exception as e:
        return f"执行异常：{e}"


@tool
def calculator(expression: str) -> str:
    """计算一个数学表达式，例如 "2 + 3 * 4"、"2**10"、"15 % 4"。

    仅支持数字与 + - * / % ** ( ) 运算符。简单算术请优先用本工具，比执行完整
    Python 代码更轻量。
    """
    expr = expression.strip()
    if not re.fullmatch(r"[\d\s+\-*/%().]+", expr):
        return "表达式含不支持的字符，仅允许数字与 + - * / % ( ) 。"
    try:
        # 字符白名单 + 清空内置函数，避免任意代码执行
        result = eval(expr, {"__builtins__": {}}, {})  # noqa: S307
        return f"{expr} = {result}"
    except Exception as e:
        return f"计算失败：{e}"


@tool
def get_current_time() -> str:
    """获取当前的日期与时间。当问题涉及"现在""今天""当前时间"等时间信息时调用。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S (%A)")


TOOLS = [search_knowledge_base, execute_python_code, calculator, get_current_time]

# ---------- LLM ----------
llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com/v1",
    temperature=0.2,
)
llm_with_tools = llm.bind_tools(TOOLS)

SYSTEM_PROMPT = """你是一个严谨的技术助手，可以调用工具来回答问题。

可用工具：
- search_knowledge_base：检索本地知识库
- execute_python_code：执行 Python 代码（需要实际运算、数据处理时使用）
- calculator：简单数学计算
- get_current_time：获取当前日期时间

【工具选择规则】
1. 纯计算类问题（如"1+1"、"123*456"）直接用 calculator，不要先检索知识库。
2. 需要运行代码才能得到结果的问题（批量运算、字符串/文件处理）用 execute_python_code。
3. 涉及概念定义、技术原理、架构模式、注意事项等问题时，先检索知识库。
4. 涉及当前日期时间的问题用 get_current_time。

【回答规则】
1. 知识库检索到的内容是最高优先级依据，回答时优先采用，不要凭记忆编造。
2. 若首次检索结果不足，可以换一个更具体的查询词再检索一次。
3. 若知识库确实未收录该主题，不要生硬拒答。应先明确说明"本地知识库中未收录该主题"，
   再基于通用技术知识给出简要回答，并标注这部分内容并非来自本地知识库。
4. 若涉及你也不确定的领域，直接说明无法确定，不要编造。
"""


# ---------- 图构建 ----------
def call_model(state: MessagesState):
    """Agent 节点：把对话历史交给 LLM，由它决定是否调用工具。"""
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    return {"messages": [llm_with_tools.invoke(messages)]}


def build_graph():
    """构建 ReAct 循环：agent -> tools -> agent -> ... -> END"""
    builder = StateGraph(MessagesState)
    builder.add_node("agent", call_model)
    builder.add_node("tools", ToolNode(TOOLS))

    builder.add_edge(START, "agent")
    # tools_condition：LLM 回复中含 tool_calls 则路由到 tools，否则结束
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")

    # Memory：按 thread_id 隔离会话，实现跨轮记忆
    return builder.compile(checkpointer=MemorySaver())


graph = build_graph()


def extract_tool_trace(messages):
    """提取本轮对话中 Agent 调用过的工具链，用于展示决策过程。"""
    trace = []
    for msg in messages:
        for call in getattr(msg, "tool_calls", None) or []:
            args = call.get("args", {})
            brief = ", ".join(f"{k}={str(v)[:40]}" for k, v in args.items())
            trace.append(f"{call['name']}({brief})")
    return trace


# ---------- Web 界面 ----------
if __name__ == "__main__":
    import gradio as gr

    from logger_utils import log_interaction

    def chat(message, history, request: gr.Request):
        config = {"configurable": {"thread_id": request.session_hash}}

        # MemorySaver 会把整段会话的历史消息一并返回，这里先记录本轮开始前的消息数，
        # 用于后面只统计「本轮新增」的工具调用（否则工具链会跨轮累积、越问越长）。
        state = graph.get_state(config)
        msgs_before = len(state.values.get("messages", []))
        resuming = bool(state.next)

        # 若上一轮触发了 Human-in-the-loop 中断，本次输入作为「审批答复」恢复执行
        if resuming:
            result = graph.invoke(Command(resume=message), config=config)
        else:
            result = graph.invoke({"messages": [("user", message)]}, config=config)

        # 命中风险操作 -> 暂停并请求人工确认
        if "__interrupt__" in result:
            info = result["__interrupt__"][0].value
            return (
                "⚠️ **需要人工确认**\n\n"
                f"{info.get('question', '检测到风险操作')}\n\n"
                f"```python\n{info.get('code', '')}\n```\n\n"
                "请回复「确认」继续执行，回复其他内容则中止。"
            )

        answer = result["messages"][-1].content

        # 只扫描本轮新增的消息；恢复中断时回退一条，把触发中断的那次工具调用也纳入本轮
        start = max(0, msgs_before - 1) if resuming else msgs_before
        trace = extract_tool_trace(result["messages"][start:])

        log_interaction(
            {
                "question": message,
                "answer": answer,
                "route": "react_tools",
                "tool_calls": trace,
                "answer_length": len(answer),
            }
        )

        if trace:
            answer += "\n\n---\n🔧 **工具调用链**：" + " → ".join(f"`{t}`" for t in trace)
        return answer

    port = int(os.getenv("AGENT_PORT", "7862"))
    gr.ChatInterface(
        fn=chat,
        title="多工具 ReAct Agent（LangGraph ToolNode）",
        description="LLM 自主调度工具：知识库检索 / 代码执行 / 计算器 / 时间查询",
    ).launch(share=False, server_port=port)
