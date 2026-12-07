# -*- coding: utf-8 -*-
"""检查当前 LLM provider 是否可用，并给出延迟与本地模型提示。

用法：
    python scripts/check_provider.py
    python scripts/check_provider.py --timeout 20

说明：
  - 只打印 provider 类型、host、模型名与耗时，不打印 API Key；
  - 先试 models.list，失败再试一次最小 chat completion；
  - 本地端点（Ollama）允许使用占位 Key。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.core.config import get_settings


def provider_of(base_url: str) -> tuple[str, str]:
    host = urlparse(base_url).hostname or ""
    if "deepseek" in host:
        return "deepseek", host
    if host in {"127.0.0.1", "localhost", "::1"}:
        return "local", host
    return "custom", host


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="LLM provider 自检")
    parser.add_argument("--timeout", type=float, default=15.0)
    args = parser.parse_args()

    settings = get_settings()
    provider, host = provider_of(settings.llm_base_url)
    print("=" * 64)
    print("  LLM Provider 自检")
    print("=" * 64)
    print(f"  profile  : {settings.app_profile}")
    print(f"  scene    : {settings.scene}")
    print(f"  provider : {provider}")
    print(f"  host     : {host}")
    print(f"  model    : {settings.llm_model}")
    print(f"  key      : {'已配置' if settings.deepseek_api_key else '未配置（本地端点可用占位 Key）'}")
    print("-" * 64)

    try:
        from openai import OpenAI
    except ImportError:
        print("  ❌ 未安装 openai SDK，请先 pip install -r requirements.txt")
        return 1

    client = OpenAI(
        api_key=settings.deepseek_api_key or "not-needed",
        base_url=settings.llm_base_url,
        timeout=args.timeout,
    )

    started = time.perf_counter()
    try:
        models = client.models.list()
        elapsed = (time.perf_counter() - started) * 1000
        names = [m.id for m in models.data][:5]
        print(f"  ✅ models.list 可用（{elapsed:.0f} ms）")
        print(f"     可见模型：{', '.join(names) if names else '（空）'}")
        return 0
    except Exception as exc:  # noqa: BLE001 - 端点不一定实现 models.list
        print(f"  ⚠️ models.list 不可用（{type(exc).__name__}），尝试最小对话…")

    started = time.perf_counter()
    try:
        result = client.chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": "user", "content": "只回复 ok"}],
            max_tokens=4,
            temperature=0,
        )
        elapsed = (time.perf_counter() - started) * 1000
        content = (result.choices[0].message.content or "").strip()
        print(f"  ✅ chat 可用（{elapsed:.0f} ms）：{content[:40]}")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"  ❌ chat 失败：{type(exc).__name__}: {exc}")
        if provider == "local":
            print("     本地模型未就绪，请先：ollama pull qwen2.5:7b")
            print("     并确认 ollama serve 正在运行（默认 127.0.0.1:11434）。")
        else:
            print("     检查 .env 中的 DEEPSEEK_API_KEY、网络与 LLM_BASE_URL。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
