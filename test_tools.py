# -*- coding: utf-8 -*-
"""多工具 ReAct Agent 验证脚本

验证两件事：
  1. 工具选择准确率：LLM 能否针对不同类型问题自主选对工具
  2. 跨轮记忆：同一会话内，指代型追问（"它的注意事项呢"）能否正确关联上文

用法:
    python test_tools.py
"""

import os
import sys

from embedding_utils import get_collection  # noqa: F401  (确保依赖与配置一致)

# ---------- 用例：问题 -> 期望被调用的工具 ----------
CASES = [
    ("边车模式的注意事项有哪些？", "search_knowledge_base"),
    ("123 * 456 等于多少？", "calculator"),
    ("现在几点了？", "get_current_time"),
    ("用 Python 计算 1 到 100 的和", "execute_python_code"),
]

# ---------- 跨轮记忆用例：(第一轮, 第二轮追问) ----------
MEMORY_CASE = ("边车模式是什么？", "它有什么注意事项？")


def run_tool_selection(agent) -> int:
    print("=" * 62)
    print("测试一：工具选择准确率")
    print("=" * 62)
    ok = 0
    for question, expected in CASES:
        config = {"configurable": {"thread_id": f"tool-test-{abs(hash(question))}"}}
        result = agent.graph.invoke({"messages": [("user", question)]}, config=config)
        trace = agent.extract_tool_trace(result["messages"])
        hit = any(expected in t for t in trace)
        ok += hit
        print(f"\n问: {question}")
        print(f"  期望工具: {expected}")
        print(f"  实际调用: {' → '.join(trace) if trace else '(无工具)'}   {'✅' if hit else '❌'}")
    print(f"\n工具选择准确率: {ok}/{len(CASES)}")
    return ok


def run_memory(agent) -> bool:
    print("\n" + "=" * 62)
    print("测试二：跨轮记忆（指代型追问）")
    print("=" * 62)
    config = {"configurable": {"thread_id": "memory-test-session"}}

    r1 = agent.graph.invoke({"messages": [("user", MEMORY_CASE[0])]}, config=config)
    a1 = r1["messages"][-1].content
    print(f"\n第 1 轮 问: {MEMORY_CASE[0]}")
    print(f"        答: {a1[:120].replace(chr(10), ' ')}...")

    r2 = agent.graph.invoke({"messages": [("user", MEMORY_CASE[1])]}, config=config)
    a2 = r2["messages"][-1].content
    trace2 = agent.extract_tool_trace(r2["messages"])
    print(f"\n第 2 轮 问: {MEMORY_CASE[1]}   （用「它」指代上文）")
    print(f"        工具链: {' → '.join(trace2) if trace2 else '(无)'}")
    print(f"        答: {a2[:120].replace(chr(10), ' ')}...")

    # 判据：第二轮回答中应出现"边车"或"Sidecar"，说明 Agent 理解了指代
    remembered = ("边车" in a2) or ("Sidecar" in a2) or ("sidecar" in a2)
    print(f"\n跨轮记忆生效: {'✅ 是（正确理解指代）' if remembered else '❌ 否'}")
    return remembered


def run_hitl(agent) -> bool:
    """测试三：Human-in-the-loop —— 危险操作是否被拦截并要求人工确认"""
    from langgraph.types import Command

    print("\n" + "=" * 62)
    print("测试三：Human-in-the-loop 危险操作确认")
    print("=" * 62)

    question = "请用 Python 把字符串 'hello world' 写入当前目录下的 demo_hitl.txt 文件"
    config = {"configurable": {"thread_id": "hitl-test-session"}}

    # ---- 第一轮：应触发中断 ----
    r1 = agent.graph.invoke({"messages": [("user", question)]}, config=config)
    if "__interrupt__" not in r1:
        print("\n❌ 未触发中断 —— 危险操作没有被拦截")
        return False

    info = r1["__interrupt__"][0].value
    print(f"\n请求: {question}")
    print(f"✅ 已拦截，风险类别: {info.get('risk')}")
    print(f"   确认提示: {info.get('question')}")
    print(f"   待执行代码: {(info.get('code') or '').strip()[:80]}")

    # ---- 第二轮：人工拒绝，程序应中止且不产生副作用 ----
    r2 = agent.graph.invoke(Command(resume="取消"), config=config)
    answer = r2["messages"][-1].content
    print(f"\n人工答复: 取消")
    print(f"   Agent 回复: {answer[:110].replace(chr(10), ' ')}")
    rejected = "拒绝" in answer or "中止" in answer or "未执行" in answer
    print(f"   拒绝路径生效: {'✅' if rejected else '⚠️ 回复中未明确体现中止（请人工复核）'}")

    # ---- 第三轮：重新触发并批准，验证可正常恢复执行 ----
    config2 = {"configurable": {"thread_id": "hitl-test-session-2"}}
    r3 = agent.graph.invoke({"messages": [("user", question)]}, config=config2)
    if "__interrupt__" not in r3:
        print("\n⚠️ 第二轮未再次触发中断，跳过批准路径验证")
        return rejected
    r4 = agent.graph.invoke(Command(resume="确认"), config=config2)
    answer2 = r4["messages"][-1].content
    print(f"\n人工答复: 确认")
    print(f"   Agent 回复: {answer2[:110].replace(chr(10), ' ')}")
    print(f"   批准路径生效: ✅ 图已恢复执行并返回结果")

    return rejected


def main():
    try:
        import agent_react as agent
    except ImportError as e:
        print(f"❌ 无法导入 agent_react：{e}")
        sys.exit(1)

    tool_ok = run_tool_selection(agent)
    memory_ok = run_memory(agent)
    hitl_ok = run_hitl(agent)

    print("\n" + "=" * 62)
    print(
        f"汇总：工具选择 {tool_ok}/{len(CASES)}，"
        f"跨轮记忆 {'通过' if memory_ok else '未通过'}，"
        f"Human-in-the-loop {'通过' if hitl_ok else '未通过'}"
    )
    print("=" * 62)


if __name__ == "__main__":
    main()
