"""JSON views of graph state, including LangChain messages."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import BaseMessage


def to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, BaseMessage):
        return {
            "type": value.type,
            "name": getattr(value, "name", None),
            "content": value.content
            if isinstance(value.content, str)
            else to_jsonable(value.content),
        }
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if hasattr(value, "model_dump"):
        return to_jsonable(value.model_dump())
    return str(value)
