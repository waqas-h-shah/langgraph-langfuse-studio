"""Run the golden dataset through the compiled graph."""

from __future__ import annotations

import logging
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from studio.config import Settings
from studio.evals.dataset import load_dataset
from studio.evals.rubric import score_case
from studio.graph.builder import build_graph
from studio.observability.scores import ScoreLogger
from studio.observability.tracing import TraceStore
from studio.runtime import execute

logger = logging.getLogger("studio.evals")

_SCORE_NAMES = ("completeness", "fact_adherence", "latency_score", "revision_score")


class CaseResult(BaseModel):
    case_id: str
    task: str
    passed: bool
    completeness: float
    fact_adherence: float
    latency_ms: float
    latency_score: float
    revision_count: int
    revision_score: float
    status: str
    trace_id: str | None = None
    missing_topics: list[str] = Field(default_factory=list)
    missing_facts: list[str] = Field(default_factory=list)
    missing_citations: list[str] = Field(default_factory=list)


class EvalReport(BaseModel):
    dataset: str
    case_count: int
    passed_count: int
    aggregates: dict[str, float]
    results: list[CaseResult]
    pushed: bool = False


def run_evaluation(
    *,
    settings: Settings | None = None,
    graph: Any | None = None,
    store: TraceStore | None = None,
    case_ids: list[str] | None = None,
    langfuse_client: Any | None = None,
    push_scores: bool = False,
    dataset_name: str = "studio-golden",
) -> EvalReport:
    settings = settings or Settings()
    store = store or TraceStore()
    compiled = graph or build_graph()
    cases = load_dataset(settings.dataset_path)
    if case_ids:
        wanted = set(case_ids)
        cases = [case for case in cases if case.id in wanted]
        missing = wanted.difference(case.id for case in cases)
        if missing:
            raise KeyError(f"Unknown eval cases: {sorted(missing)}")

    results: list[CaseResult] = []
    for case in cases:
        thread_id = f"eval-{case.id}-{uuid4().hex[:8]}"
        run = execute(
            compiled,
            case.task,
            settings=settings,
            store=store,
            thread_id=thread_id,
            max_revisions=case.max_revisions,
            tags=["eval", case.id],
            metadata={"case_id": case.id},
            user_id="eval-runner",
            langfuse_client=langfuse_client,
        )
        state = run.state
        scored = score_case(
            case,
            answer=str(state.get("final_answer") or ""),
            latency_ms=run.latency_ms,
            revision_count=int(state.get("revision_count") or 0),
        )
        result = CaseResult(
            case_id=case.id,
            task=case.task,
            status=str(state.get("status") or ""),
            trace_id=run.trace_id,
            **scored,
        )
        results.append(result)
        score_logger = ScoreLogger(
            store=store,
            langfuse_client=langfuse_client if push_scores else None,
        )
        for name in _SCORE_NAMES:
            score_logger.log(
                name=name,
                value=float(getattr(result, name)),
                trace_id=run.trace_id,
                comment=case.id,
                session_id=thread_id,
            )

    aggregates = _aggregates(results)
    pushed = False
    if push_scores and langfuse_client is not None:
        pushed = _push(langfuse_client, dataset_name, results)
    return EvalReport(
        dataset=str(settings.dataset_path),
        case_count=len(results),
        passed_count=sum(1 for item in results if item.passed),
        aggregates=aggregates,
        results=results,
        pushed=pushed,
    )


def _aggregates(results: list[CaseResult]) -> dict[str, float]:
    if not results:
        return {name: 0.0 for name in (*_SCORE_NAMES, "pass_rate")}
    totals = {name: 0.0 for name in _SCORE_NAMES}
    for item in results:
        for name in _SCORE_NAMES:
            totals[name] += float(getattr(item, name))
    count = len(results)
    aggregates = {name: round(total / count, 4) for name, total in totals.items()}
    aggregates["pass_rate"] = round(
        sum(1 for item in results if item.passed) / count,
        4,
    )
    return aggregates


def _push(client: Any, dataset_name: str, results: list[CaseResult]) -> bool:
    try:
        client.create_dataset(
            name=dataset_name,
            description="Offline golden set for the multi-agent studio.",
        )
        for result in results:
            client.create_dataset_item(
                dataset_name=dataset_name,
                id=f"studio-{result.case_id}",
                input={"task": result.task},
                expected_output={"passed": True},
                metadata={"case_id": result.case_id},
            )
    except Exception as exc:
        logger.warning("Langfuse dataset push failed: %s", exc)
        return False
    return True
