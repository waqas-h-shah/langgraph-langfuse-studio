from studio.evals.runner import run_evaluation
from studio.observability.tracing import TraceStore


class _RecordingLangfuse:
    def __init__(self) -> None:
        self.datasets: list[str] = []
        self.items: list[str] = []
        self.scores: list[tuple[str, float]] = []

    def create_dataset(self, **kwargs):
        self.datasets.append(kwargs["name"])

    def create_dataset_item(self, **kwargs):
        self.items.append(kwargs["id"])

    def create_score(self, **kwargs):
        self.scores.append((kwargs["name"], kwargs["value"]))


def test_eval_runner_passes_the_golden_set_offline(settings, graph):
    store = TraceStore()
    report = run_evaluation(settings=settings, graph=graph, store=store, push_scores=False)
    assert report.case_count == 4
    assert report.passed_count == 4
    assert report.pushed is False
    assert report.aggregates["completeness"] == 1.0
    assert report.aggregates["fact_adherence"] == 1.0
    assert report.aggregates["pass_rate"] == 1.0
    assert report.aggregates["revision_score"] == 1.0
    for result in report.results:
        assert result.passed, result.model_dump()
        assert result.revision_count == 0
        assert result.status == "approved"
        assert result.trace_id
        trace = store.get(result.trace_id)
        assert trace is not None
        assert any(score.name == "completeness" for score in trace.scores)


def test_eval_runner_filters_cases_and_pushes_scores(settings, graph):
    client = _RecordingLangfuse()
    report = run_evaluation(
        settings=settings,
        graph=graph,
        case_ids=["checkpointing"],
        langfuse_client=client,
        push_scores=True,
        dataset_name="studio-golden",
    )
    assert report.case_count == 1
    assert report.results[0].case_id == "checkpointing"
    assert report.pushed is True
    assert client.datasets == ["studio-golden"]
    assert client.items == ["studio-checkpointing"]
    assert {name for name, _ in client.scores} >= {
        "completeness",
        "fact_adherence",
        "latency_score",
        "revision_score",
    }


def test_langfuse_push_failure_is_reported(settings, graph):
    class Boom:
        def create_score(self, **kwargs):
            return None

        def create_dataset(self, **kwargs):
            raise RuntimeError("langfuse down")

    report = run_evaluation(
        settings=settings,
        graph=graph,
        case_ids=["checkpointing"],
        langfuse_client=Boom(),
        push_scores=True,
    )
    assert report.passed_count == 1
    assert report.pushed is False


def test_unknown_eval_case_raises(settings, graph):
    try:
        run_evaluation(settings=settings, graph=graph, case_ids=["missing"])
    except KeyError as exc:
        assert "missing" in str(exc)
    else:
        raise AssertionError("expected an unknown-case error")
