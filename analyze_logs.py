import json
from collections import Counter

LOG_FILE = "./logs.jsonl"

def show_bad_cases():
    """打印所有坏 Case"""
    print("=" * 60)
    print("📋 坏 Case 列表")
    print("=" * 60)
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            if data.get("type") == "bad_case":
                print(f"\n❌ 问题: {data['question']}")
                print(f"💬 回答: {data['answer'][:100]}...")
                print(f"📌 原因: {data.get('reason', '待分析')}")
                print(f"🕒 时间: {data['timestamp']}")
                print("-" * 40)

def show_stats():
    """统计路由分布"""
    routes = []
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            if "route" in data:
                routes.append(data["route"])
    print("📊 路由统计:", Counter(routes))

if __name__ == "__main__":
    show_stats()
    show_bad_cases()