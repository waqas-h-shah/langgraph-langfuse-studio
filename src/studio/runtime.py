"""One place that runs the graph with tracing attached."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from langgraph.graph.state import CompiledStateGraph

from studio.config import Settings
from studio.graph.state import AgentState, initial_state
from studio.observability.tracing import TraceRecord, TraceStore, trace_session

TERMINAL_STATUSES = frozenset({"approved", "max_revisions_reached", "completed"})


@dataclass
class RunResult:
    state: AgentState
    latency_ms: float
    trace_id: str | None
    trace: TraceRecord | None
    cached: bool = False


def run_config(
    *,
    thread_id: str,
    handlers: list[Any],
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    user_id: str | None = None,
    force_reject: bool = False,
) -> dict[str, Any]:
    return {
        "recursion_limit": 50,
        "callbacks": handlers,
        "tags": list(tags or []),
        "metadata": {"thread_id": thread_id, **(metadata or {})},
        "configurable": {
            "thread_id": thread_id,
            "force_reject": force_reject,
            "user_id": user_id,
        },
    }


def thread_snapshot(graph: CompiledStateGraph, thread_id: str) -> Any:
    return graph.get_state({"configurable": {"thread_id": thread_id}})


def execute(
    graph: CompiledStateGraph,
    task: str,
    *,
    settings: Settings,
    store: TraceStore,
    thread_id: str,
    max_revisions: int,
    user_id: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    force_reject: bool = False,
    langfuse_client: Any | None = None,
    restart: bool = False,
) -> RunResult:
    if restart:
        delete_thread(graph, thread_id)
    elif not force_reject:
        cached = _cached_result(graph, thread_id)
        if cached is not None:
            trace = store.latest_for_session(thread_id)
            return RunResult(
                state=cached,
                latency_ms=0.0,
                trace_id=trace.trace_id if trace else None,
                trace=trace,
                cached=True,
            )

    payload = initial_state(task, max_revisions=max_revisions)
    started = time.perf_counter()
    with trace_session(
        settings,
        store=store,
        session_id=thread_id,
        user_id=user_id,
        tags=tags,
        metadata=metadata,
        langfuse_client=langfuse_client,
    ) as (handlers, local):
        config = run_config(
            thread_id=thread_id,
            handlers=handlers,
            tags=tags,
            metadata=metadata,
            user_id=user_id,
            force_reject=force_reject,
        )
        state = graph.invoke(payload, config)
    latency_ms = (time.perf_counter() - started) * 1000
    trace = local.trace
    if trace is not None and trace.ended_at is None:
        trace.ended_at = time.perf_counter()
        store.upsert(trace)
    return RunResult(
        state=state,
        latency_ms=latency_ms,
        trace_id=trace.trace_id if trace else None,
        trace=trace,
        cached=False,
    )


def _cached_result(graph: CompiledStateGraph, thread_id: str) -> AgentState | None:
    try:
        snapshot = thread_snapshot(graph, thread_id)
    except Exception:
        return None
    values = getattr(snapshot, "values", None) or {}
    if values.get("status") in TERMINAL_STATUSES and values.get("final_answer"):
        return values
    return None


def delete_thread(graph: CompiledStateGraph, thread_id: str) -> None:
    saver = getattr(graph, "checkpointer", None)
    delete = getattr(saver, "delete_thread", None)
    if callable(delete):
        delete(thread_id)
