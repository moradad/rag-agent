# -*- coding: utf-8 -*-
"""反馈收集：把用户对回答的评价追加写入 JSONL。

设计取舍：
  - 不改造 logger_utils（它服务于问答日志），反馈单独一个文件，便于导出与统计；
  - 追加写 + 线程锁，单条毫秒级；
  - 路径每次从环境变量读取，方便测试时指向临时目录。
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from app.security.redaction import redact_mapping

_lock = threading.Lock()


def _redaction_enabled() -> bool:
    return os.getenv("PII_REDACTION_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"}


def get_feedback_path() -> Path:
    """反馈文件路径：FEEDBACK_DIR/feedback.jsonl，默认 ./logs/feedback.jsonl。"""
    return Path(os.getenv("FEEDBACK_DIR", "logs")) / "feedback.jsonl"


def append_feedback(record: dict[str, Any]) -> str:
    """追加一条反馈，返回 feedback_id。"""
    path = get_feedback_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    feedback_id = uuid.uuid4().hex[:12]
    safe_record = redact_mapping(record) if _redaction_enabled() else record
    entry = {
        "feedback_id": feedback_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        **safe_record,
    }
    line = json.dumps(entry, ensure_ascii=False) + "\n"
    with _lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
    return feedback_id
