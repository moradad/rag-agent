import gradio as gr
import json
import os
from collections import Counter

LOG_DIR = "./logs"  # 改用目录，与 logger_utils 保持一致

def load_logs(date_str=None):
    """如果指定日期（如 '2026-09-02'），则只读取该日期的日志；否则读取所有日志"""
    if date_str:
        file_path = os.path.join(LOG_DIR, f"{date_str}.jsonl")
        if not os.path.exists(file_path):
            return []
        with open(file_path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    else:
        # 读取所有日期文件合并
        all_logs = []
        if not os.path.exists(LOG_DIR):
            return []
        for fname in os.listdir(LOG_DIR):
            if fname.endswith(".jsonl"):
                with open(os.path.join(LOG_DIR, fname), "r", encoding="utf-8") as f:
                    all_logs.extend([json.loads(line) for line in f if line.strip()])
        return all_logs

def get_stats():
    logs = load_logs()
    routes = [log.get("route", "unknown") for log in logs if "route" in log]
    route_counts = dict(Counter(routes))
    
    bad_cases = [log for log in logs if log.get("type") == "bad_case"]
    
    return {
        "total": len(logs),
        "route_counts": route_counts,
        "bad_cases": bad_cases,
        "bad_count": len(bad_cases)
    }

def render_dashboard():
    stats = get_stats()
    
    overview = f"""
    ### 📊 系统运行概览
    - **总交互次数**: {stats['total']}
    - **坏 Case 数**: {stats['bad_count']}
    - **路由分布**: {stats['route_counts']}
    """
    
    bad_html = "<h3>❌ 坏 Case 列表</h3>"
    if stats['bad_cases']:
        bad_html += "<table border='1' style='width:100%; border-collapse:collapse;'>"
        bad_html += "<tr style='background:#f0f0f0;'><th>时间</th><th>会话ID</th><th>问题</th><th>回答（前50字）</th><th>原因</th></tr>"
        for case in stats['bad_cases']:
            answer_short = case['answer'][:50] + "..." if len(case['answer']) > 50 else case['answer']
            session_short = case.get('session_id', 'N/A')[:8]  # 只显示前8位
            bad_html += f"""
            <tr>
                <td>{case['timestamp'][:16]}</td>
                <td><code>{session_short}</code></td>
                <td><strong>{case['question']}</strong></td>
                <td>{answer_short}</td>
                <td><span style='color:red;'>{case.get('reason', '待分析')}</span></td>
            </tr>
            """
        bad_html += "</table>"
    else:
        bad_html += "<p>🎉 暂无坏 Case，继续加油！</p>"
    
    return overview + "\n\n" + bad_html

# ---------- 界面 ----------
with gr.Blocks(title="CodeBuddy Agent 数据看板") as demo:
    gr.Markdown("# 📈 CodeBuddy Agent - 数据飞轮看板")
    
    with gr.Tab("📊 概览"):
        stats_output = gr.Markdown("加载中...")
        refresh_btn = gr.Button("🔄 刷新数据")
        refresh_btn.click(fn=render_dashboard, outputs=stats_output)
        demo.load(fn=render_dashboard, outputs=stats_output)
    
    with gr.Tab("📋 坏 Case 详情"):
        bad_output = gr.Markdown("加载中...")
        refresh_btn2 = gr.Button("🔄 刷新坏 Case")
        refresh_btn2.click(fn=render_dashboard, outputs=bad_output)
        demo.load(fn=render_dashboard, outputs=bad_output)

if __name__ == "__main__":
    demo.launch(share=False, server_port=7861)