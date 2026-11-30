"""Local trace trees and optional Langfuse callback wiring.

LangChain run ids become spans. LLM spans carry token counts from
``usage_metadata`` and a small public price table (the fake model is free).
When Langfuse keys are absent, only this recorder runs. When they are present,
the Langfuse ``CallbackHandler`` is attached as well and
``propagate_attributes`` sets ``session_id``, ``user_id``, tags, and metadata.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from threading import Lock
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from studio.config import Settings

# USD per token. Figures are public list prices, used only for local estimates.
_PRICES: dict[str, dict[str, float]] = {
    "fake-studio-v1": {"input": 0.0, "output": 0.0},
    "gpt-4o-mini": {"input": 0.15 / 1_000_000, "output": 0.60 / 1_000_000},
    "claude-3-5-haiku-latest": {"input": 0.80 / 1_000_000, "output": 4.0 / 1_000_000},
}


def estimate_cost(model: str | None, input_tokens: int, output_tokens: int) -> float:
    prices = _PRICES.get(model or "", {"input": 0.0, "output": 0.0})
    return input_tokens * prices["input"] + output_tokens * prices["output"]


def jsonable(value: Any, *, limit: int = 4000) -> Any:
    """Best-effort JSON view of callback payloads."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "…"
    if isinstance(value, dict):
        return {str(key): jsonable(item, limit=limit) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item, limit=limit) for item in value]
    content = getattr(value, "content", None)
    if content is not None and hasattr(value, "type"):
        return {
            "type": getattr(value, "type", type(value).__name__),
            "name": getattr(value, "name", None),
            "content": jsonable(content, limit=limit),
        }
    if hasattr(value, "model_dump"):
        try:
            return jsonable(value.model_dump(), limit=limit)
        except Exception:
            return str(value)[:limit]
    return str(value)[:limit]


@dataclass
class SpanRecord:
    id: str
    parent_id: str | None
    name: str
    type: str
    start_time: float
    end_time: float | None = None
    latency_ms: float | None = None
    status: str = "running"
    input: Any = None
    output: Any = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    model: str | None = None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "parent_id": self.parent_id,
            "name": self.name,
            "type": self.type,
            "latency_ms": self.latency_ms,
            "status": self.status,
            "input": self.input,
            "output": self.output,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "model": self.model,
            "error": self.error,
        }


@dataclass
class ScoreRecord:
    name: str
    value: float
    comment: str | None = None
    trace_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "comment": self.comment,
            "trace_id": self.trace_id,
        }


@dataclass
class TraceRecord:
    trace_id: str
    session_id: str | None
    user_id: str | None
    tags: list[str]
    metadata: dict[str, Any]
    started_at: float
    spans: list[SpanRecord] = field(default_factory=list)
    scores: list[ScoreRecord] = field(default_factory=list)
    ended_at: float | None = None

    @property
    def latency_ms(self) -> float:
        end = self.ended_at if self.ended_at is not None else time.perf_counter()
        return (end - self.started_at) * 1000

    @property
    def total_tokens(self) -> int:
        return sum(span.total_tokens for span in self.spans)

    @property
    def total_cost_usd(self) -> float:
        return sum(span.cost_usd for span in self.spans)

    def summary(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "tags": list(self.tags),
            "metadata": self.metadata,
            "latency_ms": round(self.latency_ms, 3),
            "total_tokens": self.total_tokens,
            "total_cost_usd": self.total_cost_usd,
            "span_count": len(self.spans),
            "scores": [score.as_dict() for score in self.scores],
        }

    def tree(self) -> dict[str, Any]:
        nodes = {span.id: {**span.as_dict(), "children": []} for span in self.spans}
        roots: list[dict[str, Any]] = []
        for span in self.spans:
            node = nodes[span.id]
            parent = nodes.get(span.parent_id or "")
            if parent is None:
                roots.append(node)
            else:
                parent["children"].append(node)
        payload = self.summary()
        payload["roots"] = roots
        return payload


class TraceStore:
    """In-process traces keyed by id and by session (thread) id."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._by_id: dict[str, TraceRecord] = {}
        self._by_session: dict[str, list[str]] = {}

    def upsert(self, trace: TraceRecord) -> None:
        with self._lock:
            self._by_id[trace.trace_id] = trace
            if trace.session_id:
                bucket = self._by_session.setdefault(trace.session_id, [])
                if trace.trace_id not in bucket:
                    bucket.append(trace.trace_id)

    def get(self, trace_id: str) -> TraceRecord | None:
        with self._lock:
            return self._by_id.get(trace_id)

    def latest_for_session(self, session_id: str) -> TraceRecord | None:
        with self._lock:
            ids = self._by_session.get(session_id) or []
            if not ids:
                return None
            return self._by_id.get(ids[-1])

    def list(self) -> list[TraceRecord]:
        with self._lock:
            return list(self._by_id.values())


def _run_name(serialized: dict[str, Any] | None, kwargs: dict[str, Any]) -> str:
    if kwargs.get("name"):
        return str(kwargs["name"])
    if serialized:
        name = serialized.get("name")
        if name:
            return str(name)
        ident = serialized.get("id")
        if isinstance(ident, list) and ident:
            return str(ident[-1])
    return "runnable"


class LocalTraceCallbackHandler(BaseCallbackHandler):
    """Records a parent/child span tree for one graph run."""

    def __init__(
        self,
        *,
        store: TraceStore | None = None,
        session_id: str | None = None,
        user_id: str | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.store = store or TraceStore()
        self.session_id = session_id
        self.user_id = user_id
        self.tags = list(tags or [])
        self.metadata = dict(metadata or {})
        self.trace: TraceRecord | None = None
        self._spans: dict[str, SpanRecord] = {}

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._start(
            run_id=run_id,
            parent_run_id=parent_run_id,
            name=_run_name(serialized, kwargs),
            span_type="chain",
            payload=inputs,
            tags=tags,
            metadata=metadata,
        )

    def on_chain_end(
        self,
        outputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        del parent_run_id, kwargs
        self._end(run_id, output=outputs, status="ok")

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        del parent_run_id, kwargs
        self._end(run_id, status="error", error=str(error))

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._start(
            run_id=run_id,
            parent_run_id=parent_run_id,
            name=_run_name(serialized, kwargs),
            span_type="llm",
            payload=messages,
            tags=tags,
            metadata=metadata,
        )

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if str(run_id) in self._spans:
            return
        self._start(
            run_id=run_id,
            parent_run_id=parent_run_id,
            name=_run_name(serialized, kwargs),
            span_type="llm",
            payload=prompts,
            tags=tags,
            metadata=metadata,
        )

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        del parent_run_id, kwargs
        span = self._spans.get(str(run_id))
        input_tokens, output_tokens, total_tokens, model = _usage(response)
        if span is not None:
            span.input_tokens = input_tokens
            span.output_tokens = output_tokens
            span.total_tokens = total_tokens
            span.model = model
            span.cost_usd = estimate_cost(model, input_tokens, output_tokens)
        self._end(run_id, output=_llm_output(response), status="ok")

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        del parent_run_id, kwargs
        self._end(run_id, status="error", error=str(error))

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._start(
            run_id=run_id,
            parent_run_id=parent_run_id,
            name=_run_name(serialized, kwargs),
            span_type="tool",
            payload=input_str,
            tags=tags,
            metadata=metadata,
        )

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        del parent_run_id, kwargs
        self._end(run_id, output=output, status="ok")

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        del parent_run_id, kwargs
        self._end(run_id, status="error", error=str(error))

    def add_score(self, name: str, value: float, comment: str | None = None) -> None:
        if self.trace is None:
            return
        self.trace.scores.append(
            ScoreRecord(
                name=name,
                value=value,
                comment=comment,
                trace_id=self.trace.trace_id,
            )
        )
        self.store.upsert(self.trace)

    def _start(
        self,
        *,
        run_id: UUID,
        parent_run_id: UUID | None,
        name: str,
        span_type: str,
        payload: Any,
        tags: list[str] | None,
        metadata: dict[str, Any] | None,
    ) -> None:
        now = time.perf_counter()
        if self.trace is None:
            self.trace = TraceRecord(
                trace_id=str(run_id if parent_run_id is None else parent_run_id),
                session_id=self.session_id,
                user_id=self.user_id,
                tags=[*self.tags, *(tags or [])],
                metadata={**self.metadata, **(metadata or {})},
                started_at=now,
            )
        span = SpanRecord(
            id=str(run_id),
            parent_id=str(parent_run_id) if parent_run_id else None,
            name=name,
            type=span_type,
            start_time=now,
            input=jsonable(payload),
        )
        self._spans[span.id] = span
        self.trace.spans.append(span)
        self.store.upsert(self.trace)

    def _end(
        self,
        run_id: UUID,
        *,
        output: Any = None,
        status: str,
        error: str | None = None,
    ) -> None:
        span = self._spans.get(str(run_id))
        now = time.perf_counter()
        if span is not None and span.end_time is None:
            span.end_time = now
            span.latency_ms = (now - span.start_time) * 1000
            span.status = status
            span.error = error
            if output is not None:
                span.output = jsonable(output)
        if self.trace is not None:
            if span is not None and span.id == self.trace.trace_id:
                self.trace.ended_at = now
            elif self.trace.ended_at is None and status == "error":
                self.trace.ended_at = now
            self.store.upsert(self.trace)


def _usage(response: LLMResult) -> tuple[int, int, int, str | None]:
    try:
        generation = response.generations[0][0]
    except (IndexError, TypeError):
        return 0, 0, 0, None
    message = getattr(generation, "message", None)
    usage = getattr(message, "usage_metadata", None) or {}
    model = None
    if message is not None:
        model = (getattr(message, "response_metadata", None) or {}).get("model_name")
    if model is None and response.llm_output:
        model = response.llm_output.get("model_name")
    input_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (input_tokens + output_tokens))
    return input_tokens, output_tokens, total_tokens, model


def _llm_output(response: LLMResult) -> Any:
    try:
        generation = response.generations[0][0]
    except (IndexError, TypeError):
        return None
    message = getattr(generation, "message", None)
    if message is not None:
        return jsonable(message)
    return getattr(generation, "text", None)


@contextmanager
def trace_session(
    settings: Settings,
    *,
    store: TraceStore,
    session_id: str,
    user_id: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    langfuse_client: Any | None = None,
) -> Iterator[tuple[list[Any], LocalTraceCallbackHandler]]:
    """Yield callbacks for one run. Langfuse is added only when configured."""
    local = LocalTraceCallbackHandler(
        store=store,
        session_id=session_id,
        user_id=user_id,
        tags=tags,
        metadata=metadata,
    )
    handlers: list[Any] = [local]
    attributes = nullcontext()
    if settings.langfuse_enabled and langfuse_client is not None:
        from langfuse import propagate_attributes
        from langfuse.langchain import CallbackHandler

        handlers.append(CallbackHandler())
        safe_metadata = {
            key: str(value)[:200] for key, value in (metadata or {}).items() if isinstance(key, str)
        }
        attributes = propagate_attributes(
            user_id=user_id,
            session_id=session_id,
            tags=list(tags or []),
            metadata=safe_metadata or None,
            trace_name="studio-graph",
        )
    with attributes:
        yield handlers, local
