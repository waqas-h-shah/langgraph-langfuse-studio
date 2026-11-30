"""FastAPI application: invoke, stream, state, prompts, and evals."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from studio import __version__
from studio.api.schemas import EvalRequest, InvokeRequest, InvokeResponse
from studio.api.serialize import to_jsonable
from studio.config import Settings
from studio.evals.runner import run_evaluation
from studio.graph.builder import build_graph
from studio.graph.model import build_chat_model, resolve_provider
from studio.graph.state import initial_state
from studio.observability.langfuse import build_langfuse_client
from studio.observability.prompts import PromptNotFoundError, PromptRegistry
from studio.observability.tracing import TraceStore, trace_session
from studio.runtime import delete_thread, execute, run_config, thread_snapshot

_sse_headers = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    langfuse_client = build_langfuse_client(settings)
    prompts = PromptRegistry(settings, client=langfuse_client)
    model = build_chat_model(settings)
    checkpointer, connection = _checkpointer(settings)
    graph = build_graph(model=model, prompts=prompts, checkpointer=checkpointer)
    store = TraceStore()

    app = FastAPI(
        title="Observable Multi-Agent Studio",
        version=__version__,
        summary="LangGraph multi-agent workflow with Langfuse-compatible tracing.",
    )
    app.state.settings = settings
    app.state.graph = graph
    app.state.prompts = prompts
    app.state.traces = store
    app.state.langfuse = langfuse_client
    app.state.checkpointer_connection = connection
    app.state.model_provider = resolve_provider(settings)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "model_provider": app.state.model_provider,
            "langfuse_enabled": settings.langfuse_enabled,
            "checkpoint_backend": settings.checkpoint_backend,
        }

    @app.get("/prompts")
    def list_prompts() -> dict[str, Any]:
        return {"prompts": prompts.list_prompts()}

    @app.post("/threads/{thread_id}/invoke", response_model=InvokeResponse)
    def invoke(thread_id: str, body: InvokeRequest) -> InvokeResponse:
        _require_thread(thread_id)
        task = _require_task(body.task)
        try:
            result = execute(
                graph,
                task,
                settings=settings,
                store=store,
                thread_id=thread_id,
                max_revisions=body.max_revisions
                if body.max_revisions is not None
                else settings.max_revisions,
                user_id=body.user_id,
                tags=body.tags,
                metadata=body.metadata,
                force_reject=body.force_reject,
                langfuse_client=langfuse_client,
                restart=body.restart,
            )
        except PromptNotFoundError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        state = result.state
        trace = result.trace.summary() if result.trace is not None else None
        return InvokeResponse(
            thread_id=thread_id,
            status=str(state.get("status") or ""),
            final_answer=str(state.get("final_answer") or ""),
            revision_count=int(state.get("revision_count") or 0),
            route_history=list(state.get("route_history") or []),
            citations=list(state.get("citations") or []),
            latency_ms=round(result.latency_ms, 3),
            cached=result.cached,
            trace_id=result.trace_id,
            trace=trace,
        )

    @app.post("/threads/{thread_id}/stream")
    async def stream(thread_id: str, body: InvokeRequest) -> StreamingResponse:
        _require_thread(thread_id)
        task = _require_task(body.task)
        if body.restart:
            delete_thread(graph, thread_id)

        async def events() -> AsyncIterator[str]:
            max_revisions = (
                body.max_revisions if body.max_revisions is not None else settings.max_revisions
            )
            payload = initial_state(task, max_revisions=max_revisions)
            with trace_session(
                settings,
                store=store,
                session_id=thread_id,
                user_id=body.user_id,
                tags=body.tags,
                metadata=body.metadata,
                langfuse_client=langfuse_client,
            ) as (handlers, local):
                config = run_config(
                    thread_id=thread_id,
                    handlers=handlers,
                    tags=body.tags,
                    metadata=body.metadata,
                    user_id=body.user_id,
                    force_reject=body.force_reject,
                )
                try:
                    async for update in graph.astream(payload, config, stream_mode="updates"):
                        for node, node_update in update.items():
                            data = {
                                "node": node,
                                "update": to_jsonable(node_update),
                            }
                            yield _sse("node", data)
                    snapshot = thread_snapshot(graph, thread_id)
                    values = to_jsonable(getattr(snapshot, "values", {}) or {})
                    trace = local.trace.summary() if local.trace is not None else None
                    yield _sse(
                        "done",
                        {
                            "thread_id": thread_id,
                            "status": values.get("status"),
                            "final_answer": values.get("final_answer"),
                            "route_history": values.get("route_history"),
                            "revision_count": values.get("revision_count"),
                            "trace_id": local.trace.trace_id if local.trace else None,
                            "trace": trace,
                        },
                    )
                except Exception as exc:
                    yield _sse("error", {"error": str(exc)})

        return StreamingResponse(events(), media_type="text/event-stream", headers=_sse_headers)

    @app.get("/threads/{thread_id}/state")
    def state(thread_id: str) -> dict[str, Any]:
        _require_thread(thread_id)
        snapshot = thread_snapshot(graph, thread_id)
        values = getattr(snapshot, "values", None) or {}
        if not values:
            raise HTTPException(status_code=404, detail="Thread not found")
        configurable = (getattr(snapshot, "config", None) or {}).get("configurable", {})
        return {
            "thread_id": thread_id,
            "values": to_jsonable(values),
            "next": list(getattr(snapshot, "next", ()) or ()),
            "checkpoint_id": configurable.get("checkpoint_id"),
        }

    @app.get("/threads/{thread_id}/trace")
    def trace(thread_id: str) -> dict[str, Any]:
        _require_thread(thread_id)
        record = store.latest_for_session(thread_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Trace not found")
        return record.tree()

    @app.post("/evals/run")
    def evals(body: EvalRequest | None = None) -> dict[str, Any]:
        request = body or EvalRequest()
        try:
            report = run_evaluation(
                settings=settings,
                graph=graph,
                store=store,
                case_ids=request.case_ids,
                langfuse_client=langfuse_client,
                push_scores=request.push_scores,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return report.model_dump()

    return app


def main() -> None:
    import uvicorn

    uvicorn.run("studio.api.app:app", host="0.0.0.0", port=8000)


def _checkpointer(settings: Settings) -> tuple[Any, sqlite3.Connection | None]:
    if settings.checkpoint_backend == "sqlite":
        from langgraph.checkpoint.sqlite import SqliteSaver

        path = settings.resolve_path(settings.checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(path), check_same_thread=False)
        return SqliteSaver(connection), connection
    from langgraph.checkpoint.memory import MemorySaver

    return MemorySaver(), None


def _require_thread(thread_id: str) -> None:
    if not thread_id.strip():
        raise HTTPException(status_code=422, detail="thread_id must not be empty")


def _require_task(task: str) -> str:
    cleaned = task.strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail="task must not be empty")
    return cleaned


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


app = create_app()
