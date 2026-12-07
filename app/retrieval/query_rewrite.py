# -*- coding: utf-8 -*-
"""可选 LLM 查询改写；失败时回退原问题。"""
from __future__ import annotations

import logging
from typing import Any, Protocol

from app.core.config import get_settings, resolve_api_key
from app.retrieval.filters import FilterSet

logger = logging.getLogger("app.retrieval.query_rewrite")

REWRITE_PROMPT = """你是中文技术文档检索助手。请把用户问题改写成一个更适合检索 FastAPI / Starlette / Pydantic 中文文档的查询。
要求：
1. 只输出改写后的问题，不要解释，不要回答；
2. 保留原有技术标识符，例如 CORSMiddleware、APIRouter、response_model；
3. 不要引入文档中没有提到的新概念；
4. 输出不超过 120 个中文字符。

用户问题：{query}
"""


class QueryRewriter(Protocol):
    def rewrite(self, query: str) -> str: ...


class LLMQueryRewriter:
    def __init__(self, llm: Any = None):
        self._llm = llm

    def _get_llm(self) -> Any:
        if self._llm is not None:
            return self._llm
        from langchain_core.messages import HumanMessage
        from langchain_openai import ChatOpenAI

        settings = get_settings()
        self._llm = ChatOpenAI(
            model=settings.llm_model,
            api_key=resolve_api_key(settings),
            base_url=settings.llm_base_url,
            temperature=0.0,
        )
        return self._llm, HumanMessage

    def rewrite(self, query: str) -> str:
        original = query.strip()
        if not original:
            return query
        try:
            loaded = self._get_llm()
            if isinstance(loaded, tuple):
                llm, message_cls = loaded
            else:
                llm, message_cls = loaded, None
            prompt = REWRITE_PROMPT.format(query=original)
            response = llm.invoke(prompt if message_cls is None else [message_cls(content=prompt)])
            rewritten = _content_text(getattr(response, "content", response)).strip()
            rewritten = rewritten.splitlines()[0].strip() if rewritten else ""
            if not rewritten:
                return query
            logger.info("查询改写已启用")
            return rewritten[:200]
        except Exception as exc:  # noqa: BLE001 - 改写失败不能打断问答
            logger.warning("查询改写失败，使用原问题：%s", exc)
            return query


class QueryRewriteRetriever:
    def __init__(self, delegate: Any, rewriter: QueryRewriter | None = None):
        self.delegate = delegate
        self.rewriter = rewriter or LLMQueryRewriter()

    def retrieve(
        self,
        query: str,
        top_k: int,
        filters: FilterSet | None = None,
    ) -> list[RetrievalResult]:
        rewritten = self.rewriter.rewrite(query)
        target = rewritten or query
        if filters is None:
            return self.delegate.retrieve(target, top_k)
        return self.delegate.retrieve(target, top_k, filters=filters)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content or "")
