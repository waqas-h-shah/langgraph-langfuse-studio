"""HTTP payloads."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class InvokeRequest(BaseModel):
    task: str = Field(min_length=1)
    max_revisions: int | None = Field(default=None, ge=0, le=5)
    user_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    force_reject: bool = False
    restart: bool = False


class InvokeResponse(BaseModel):
    thread_id: str
    status: str
    final_answer: str
    revision_count: int
    route_history: list[str]
    citations: list[str]
    latency_ms: float
    cached: bool
    trace_id: str | None = None
    trace: dict[str, Any] | None = None


class EvalRequest(BaseModel):
    case_ids: list[str] | None = None
    push_scores: bool = False
