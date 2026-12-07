# -*- coding: utf-8 -*-
"""运维场景结构化过滤：只接受 allowlist 字段，防止任意 Chroma operator 注入。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

ALLOWED_FIELDS = (
    "kb_id",
    "doc_type",
    "system",
    "component",
    "severity",
    "env",
    "status",
    "ticket_id",
)


@dataclass(frozen=True)
class FilterSet:
    kb_id: str | None = None
    doc_type: str | None = None
    system: str | None = None
    component: str | None = None
    severity: str | None = None
    env: str | None = None
    status: str | None = None
    ticket_id: str | None = None

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> "FilterSet":
        if not data:
            return cls()
        values: dict[str, str | None] = {}
        for field in ALLOWED_FIELDS:
            raw = data.get(field)
            if raw is None:
                values[field] = None
                continue
            text = str(raw).strip()
            values[field] = text or None
        return cls(**values)

    @property
    def empty(self) -> bool:
        return all(getattr(self, field) is None for field in ALLOWED_FIELDS)

    def as_dict(self) -> dict[str, str]:
        return {field: getattr(self, field) for field in ALLOWED_FIELDS if getattr(self, field) is not None}

    def to_chroma_where(self) -> dict[str, Any] | None:
        conditions = [{field: value} for field, value in self.as_dict().items()]
        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def matches(self, metadata: Mapping[str, Any] | None) -> bool:
        meta = metadata or {}
        for field, value in self.as_dict().items():
            if str(meta.get(field, "")) != value:
                return False
        return True
