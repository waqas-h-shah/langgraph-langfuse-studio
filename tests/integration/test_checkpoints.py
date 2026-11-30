import sqlite3
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from studio.graph.builder import build_graph
from studio.graph.model import FakeStudioChatModel
from studio.graph.state import initial_state
from studio.observability.prompts import PromptRegistry


def _graph(checkpointer):
    return build_graph(
        model=FakeStudioChatModel(),
        prompts=PromptRegistry.local(),
        checkpointer=checkpointer,
    )


def test_memory_saver_keeps_state_across_compiled_graphs(task):
    saver = MemorySaver()
    config = {"configurable": {"thread_id": "memory-1"}, "recursion_limit": 50}
    first = _graph(saver)
    result = first.invoke(initial_state(task), config)
    snapshot = first.get_state(config)
    assert snapshot.values["status"] == "approved"
    assert snapshot.values["final_answer"] == result["final_answer"]
    assert snapshot.next == ()

    second = _graph(saver)
    restored = second.get_state(config)
    assert restored.values["final_answer"] == result["final_answer"]
    assert restored.values["route_history"] == result["route_history"]

    other = second.invoke(
        initial_state("How does Langfuse tracing use CallbackHandler?"),
        {"configurable": {"thread_id": "memory-2"}, "recursion_limit": 50},
    )
    assert other["task"].startswith("How does Langfuse")
    assert second.get_state(config).values["task"] == task


def test_sqlite_checkpointer_survives_a_reopened_connection(tmp_path: Path, task):
    database = tmp_path / "checkpoints.sqlite"
    config = {"configurable": {"thread_id": "sqlite-1"}, "recursion_limit": 50}
    with SqliteSaver.from_conn_string(str(database)) as saver:
        result = _graph(saver).invoke(initial_state(task), config)
        assert result["status"] == "approved"

    assert database.exists()
    with SqliteSaver.from_conn_string(str(database)) as saver:
        restored = _graph(saver).get_state(config)
        assert restored.values["final_answer"]
        assert "MemorySaver" in restored.values["final_answer"]
        assert restored.values["revision_count"] == 0

    connection = sqlite3.connect(database)
    try:
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    finally:
        connection.close()
    assert "checkpoints" in tables
