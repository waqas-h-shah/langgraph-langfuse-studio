"""Deterministic rubric scores in ``[0, 1]``.

Completeness is the share of expected topics present in the answer.
Fact adherence is the share of expected facts and citations present.
Latency degrades once the case budget is exceeded. Revision score is 1 when
the loop stayed inside its cap.
"""

from __future__ import annotations

from studio.evals.dataset import EvalCase


def coverage(needles: list[str], haystack: str) -> tuple[float, list[str]]:
    if not needles:
        return 1.0, []
    folded = haystack.casefold()
    missing = [item for item in needles if item.casefold() not in folded]
    score = (len(needles) - len(missing)) / len(needles)
    return score, missing


def latency_score(latency_ms: float, budget_ms: float) -> float:
    if budget_ms <= 0:
        return 1.0 if latency_ms <= 0 else 0.0
    if latency_ms <= budget_ms:
        return 1.0
    return max(0.0, budget_ms / latency_ms)


def revision_score(revision_count: int, max_revisions: int) -> float:
    return 1.0 if revision_count <= max_revisions else 0.0


def score_case(
    case: EvalCase,
    *,
    answer: str,
    latency_ms: float,
    revision_count: int,
) -> dict[str, object]:
    completeness, missing_topics = coverage(case.expected_topics, answer)
    fact_targets = [*case.expected_facts, *case.expected_citations]
    fact_adherence, missing_facts = coverage(fact_targets, answer)
    missing_citations = [
        item for item in case.expected_citations if item.casefold() not in answer.casefold()
    ]
    latency = latency_score(latency_ms, case.max_latency_ms)
    revisions = revision_score(revision_count, case.max_revisions)
    passed = (
        completeness >= 0.8
        and fact_adherence >= 0.8
        and revisions == 1.0
        and latency_ms <= case.max_latency_ms
    )
    return {
        "completeness": completeness,
        "fact_adherence": fact_adherence,
        "latency_ms": latency_ms,
        "latency_score": latency,
        "revision_count": revision_count,
        "revision_score": revisions,
        "passed": passed,
        "missing_topics": missing_topics,
        "missing_facts": missing_facts,
        "missing_citations": missing_citations,
    }
