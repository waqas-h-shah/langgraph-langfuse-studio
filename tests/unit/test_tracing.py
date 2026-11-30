from langchain_core.messages import HumanMessage, SystemMessage

from studio.graph.model import FakeStudioChatModel
from studio.observability.scores import ScoreLogger
from studio.observability.tracing import (
    LocalTraceCallbackHandler,
    TraceStore,
    estimate_cost,
)


def test_cost_table_charges_known_models_and_not_the_fake_model():
    assert estimate_cost("fake-studio-v1", 1000, 1000) == 0.0
    assert estimate_cost("gpt-4o-mini", 1_000_000, 0) == 0.15
    assert estimate_cost("unknown-model", 500, 500) == 0.0


def test_local_handler_records_llm_tokens_latency_and_scores():
    store = TraceStore()
    handler = LocalTraceCallbackHandler(
        store=store,
        session_id="session-1",
        user_id="user-1",
        tags=["unit"],
        metadata={"case": "trace"},
    )
    model = FakeStudioChatModel()
    model.invoke(
        [
            SystemMessage(content="Agent: research\nYou are the research agent."),
            HumanMessage(
                content=(
                    "Task:\ncheckpointing\n\nKnowledge:\n"
                    "- citation: LangGraph Persistence Guide | text: MemorySaver stores checkpoints"
                )
            ),
        ],
        config={"callbacks": [handler]},
    )
    traces = store.list()
    assert len(traces) == 1
    trace = traces[0]
    assert trace.session_id == "session-1"
    assert trace.user_id == "user-1"
    assert "unit" in trace.tags
    llm_spans = [span for span in trace.spans if span.type == "llm"]
    assert llm_spans
    assert llm_spans[0].total_tokens > 0
    assert llm_spans[0].cost_usd == 0.0
    assert llm_spans[0].latency_ms is not None
    assert llm_spans[0].status == "ok"
    assert llm_spans[0].model == "fake-studio-v1"

    ScoreLogger(store=store, handler=handler).log(
        name="completeness",
        value=0.75,
        trace_id=trace.trace_id,
        comment="unit",
    )
    stored = store.get(trace.trace_id)
    assert stored is not None
    assert stored.scores[0].name == "completeness"
    assert stored.scores[0].value == 0.75
    tree = stored.tree()
    assert tree["roots"]
    assert tree["total_tokens"] > 0
