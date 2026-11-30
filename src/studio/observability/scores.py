"""Score logging to the local trace and, when configured, Langfuse."""

from __future__ import annotations

import logging
from typing import Any

from studio.observability.tracing import (
    LocalTraceCallbackHandler,
    ScoreRecord,
    TraceRecord,
    TraceStore,
)

logger = logging.getLogger("studio.scores")


class ScoreLogger:
    def __init__(
        self,
        *,
        store: TraceStore | None = None,
        handler: LocalTraceCallbackHandler | None = None,
        langfuse_client: Any | None = None,
    ) -> None:
        self.store = store
        self.handler = handler
        self.langfuse_client = langfuse_client

    def log(
        self,
        *,
        name: str,
        value: float,
        trace_id: str | None = None,
        comment: str | None = None,
        session_id: str | None = None,
    ) -> None:
        if self.handler is not None and (
            trace_id is None or (self.handler.trace and self.handler.trace.trace_id == trace_id)
        ):
            self.handler.add_score(name, value, comment)
        elif self.store is not None and trace_id is not None:
            trace = self.store.get(trace_id)
            if trace is not None:
                _append(trace, name, value, comment)
                self.store.upsert(trace)
        if self.langfuse_client is None:
            return
        try:
            self.langfuse_client.create_score(
                name=name,
                value=float(value),
                trace_id=trace_id,
                session_id=session_id,
                comment=comment,
                data_type="NUMERIC",
            )
        except Exception as exc:
            logger.warning("Langfuse score %s was not recorded: %s", name, exc)


def _append(trace: TraceRecord, name: str, value: float, comment: str | None) -> None:
    trace.scores.append(
        ScoreRecord(name=name, value=value, comment=comment, trace_id=trace.trace_id)
    )
