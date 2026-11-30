from studio.config import Settings
from studio.graph.nodes import build_nodes
from studio.graph.state import initial_state
from studio.observability.tracing import TraceStore
from studio.runtime import execute


def test_node_callables_use_the_specialist_names(prompts):
    from studio.graph.model import FakeStudioChatModel

    nodes = build_nodes(FakeStudioChatModel(), prompts)
    assert nodes["research"].__name__ == "research_node"
    assert nodes["analyst"].__name__ == "analyst_node"
    assert nodes["writer"].__name__ == "writer_node"
    assert nodes["reviewer"].__name__ == "reviewer_node"
    assert nodes["supervisor"].__name__ == "supervisor_node"


def test_happy_path_routes_through_every_specialist(graph, task):
    state = initial_state(task, max_revisions=2)
    result = graph.invoke(state, {"configurable": {"thread_id": "happy"}, "recursion_limit": 50})
    assert result["route_history"] == [
        "supervisor",
        "research",
        "supervisor",
        "analyst",
        "supervisor",
        "writer",
        "reviewer",
        "finalize",
    ]
    assert result["decisions"] == [
        "writer->research",
        "writer->analyst",
        "writer->writer",
    ]
    assert result["status"] == "approved"
    assert result["revision_count"] == 0
    assert "LangGraph Persistence Guide" in result["citations"]
    assert "MemorySaver" in result["final_answer"]
    assert "resume" in result["final_answer"]
    assert "Sources:" in result["final_answer"]


def test_revision_loop_stops_at_the_cap(graph, task):
    state = initial_state(task, max_revisions=2)
    result = graph.invoke(
        state,
        {
            "configurable": {"thread_id": "revise", "force_reject": True},
            "recursion_limit": 50,
        },
    )
    assert result["status"] == "max_revisions_reached"
    assert result["revision_count"] == 2
    assert result["route_history"].count("writer") == 3
    assert result["route_history"].count("reviewer") == 3
    assert result["route_history"][-1] == "finalize"
    assert result["review"]["approved"] is False


def test_execute_records_a_trace_tree(graph, task, settings: Settings):
    store = TraceStore()
    run = execute(
        graph,
        task,
        settings=settings,
        store=store,
        thread_id="traced",
        max_revisions=2,
        user_id="user-7",
        tags=["integration"],
        metadata={"suite": "graph"},
    )
    assert run.trace is not None
    assert run.trace_id == run.trace.trace_id
    assert run.state["status"] == "approved"
    assert run.trace.user_id == "user-7"
    assert run.trace.session_id == "traced"
    assert run.trace.total_tokens > 0
    assert run.trace.total_cost_usd == 0.0
    types = {span.type for span in run.trace.spans}
    assert "llm" in types
    assert "tool" in types
    names = {span.name for span in run.trace.spans}
    assert "lookup_knowledge" in names
    tree = run.trace.tree()
    assert tree["roots"]
    for span in run.trace.spans:
        if span.parent_id is not None:
            assert (
                any(other.id == span.parent_id for other in run.trace.spans)
                or span.parent_id == run.trace.trace_id
            )
