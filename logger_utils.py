import json
import os
import uuid  
from datetime import datetime
from typing import Dict, Any

from app.security.redaction import redact_mapping

LOG_DIR = "./logs"


def _redaction_enabled() -> bool:
    return os.getenv("PII_REDACTION_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"}

def get_log_file_path():
    """根据当前日期生成日志文件路径，如 ./logs/2026-09-02.jsonl"""
    os.makedirs(LOG_DIR, exist_ok=True)
    date_str = datetime.now().strftime("%Y-%m-%d")
    return os.path.join(LOG_DIR, f"{date_str}.jsonl")

def generate_session_id():
    """生成一个会话 ID"""
    return str(uuid.uuid4())

def log_interaction(data: Dict[str, Any], session_id: str = None):
    """写入日志，自动添加时间戳和会话 ID（支持传入或自动生成）"""
    if session_id is None:
        session_id = generate_session_id()
    
    safe_data = redact_mapping(data) if _redaction_enabled() else data
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "session_id": session_id,
        **safe_data  # 包含 question, answer, route 等，已按需脱敏
    }
    file_path = get_log_file_path()
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

def mark_bad_case(question: str, answer: str, route: str, reason: str = "待分析", session_id: str = None):
    """专门记录坏 Case（透传 session_id）"""
    log_interaction({
        "type": "bad_case",
        "question": question,
        "answer": answer,
        "route": route,
        "reason": reason,
        "reviewed": False
    }, session_id=session_id)  # 【修复】透传 session_id，保证同一会话的坏 Case 也能关联