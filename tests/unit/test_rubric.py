from studio.evals.dataset import EvalCase
from studio.evals.rubric import latency_score, revision_score, score_case


def test_rubric_scores_coverage_latency_and_revision_cap():
    case = EvalCase(
        id="sample",
        task="checkpointing",
        expected_topics=["MemorySaver", "SQLite"],
        expected_citations=["LangGraph Persistence Guide"],
        expected_facts=["resume"],
        max_latency_ms=1000,
        max_revisions=2,
    )
    perfect = score_case(
        case,
        answer="MemorySaver and SQLite let a run resume. LangGraph Persistence Guide.",
        latency_ms=100,
        revision_count=1,
    )
    assert perfect["passed"] is True
    assert perfect["completeness"] == 1.0
    assert perfect["fact_adherence"] == 1.0
    assert perfect["revision_score"] == 1.0

    weak = score_case(
        case,
        answer="No sources here.",
        latency_ms=3000,
        revision_count=4,
    )
    assert weak["passed"] is False
    assert weak["completeness"] == 0.0
    assert weak["missing_topics"] == ["MemorySaver", "SQLite"]
    assert weak["latency_score"] == latency_score(3000, 1000)
    assert weak["revision_score"] == revision_score(4, 2)
    assert weak["latency_score"] < 1
