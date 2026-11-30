import json

from fastapi.testclient import TestClient

from studio.api.app import create_app


def test_health_prompts_invoke_state_trace_and_cache(settings):
    client = TestClient(create_app(settings))
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["model_provider"] == "fake"
    assert body["langfuse_enabled"] is False

    prompts = client.get("/prompts")
    assert prompts.status_code == 200
    names = {item["name"] for item in prompts.json()["prompts"]}
    assert names == {"supervisor", "research", "analyst", "writer", "reviewer"}

    missing = client.get("/threads/does-not-exist/state")
    assert missing.status_code == 404

    created = client.post(
        "/threads/thread-1/invoke",
        json={
            "task": "Explain LangGraph checkpointing with MemorySaver and SQLite.",
            "user_id": "user-1",
            "tags": ["api"],
        },
    )
    assert created.status_code == 200, created.text
    payload = created.json()
    assert payload["status"] == "approved"
    assert payload["cached"] is False
    assert payload["revision_count"] == 0
    assert "MemorySaver" in payload["final_answer"]
    assert payload["trace_id"]
    assert payload["trace"]["total_tokens"] > 0
    assert "research" in payload["route_history"]

    state = client.get("/threads/thread-1/state")
    assert state.status_code == 200
    assert state.json()["values"]["status"] == "approved"
    assert state.json()["next"] == []
    assert state.json()["checkpoint_id"]

    trace = client.get("/threads/thread-1/trace")
    assert trace.status_code == 200
    tree = trace.json()
    assert tree["trace_id"] == payload["trace_id"]
    assert tree["user_id"] == "user-1"
    assert tree["roots"]

    again = client.post(
        "/threads/thread-1/invoke",
        json={"task": "Explain LangGraph checkpointing with MemorySaver and SQLite."},
    )
    assert again.status_code == 200
    assert again.json()["cached"] is True
    assert again.json()["final_answer"] == payload["final_answer"]

    blank = client.post("/threads/thread-1/invoke", json={"task": "   "})
    assert blank.status_code == 422


def test_stream_emits_node_then_done(settings):
    client = TestClient(create_app(settings))
    with client.stream(
        "POST",
        "/threads/stream-1/stream",
        json={
            "task": "Explain prompt versioning, the production label, and local registry fallback."
        },
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        raw = "".join(response.iter_text())
    assert "event: node" in raw
    assert "event: done" in raw
    events = _parse_sse(raw)
    nodes = [event["data"]["node"] for event in events if event["event"] == "node"]
    assert nodes[0] == "supervisor"
    assert "research" in nodes
    assert "reviewer" in nodes
    assert nodes[-1] == "finalize"
    done = [event for event in events if event["event"] == "done"][-1]["data"]
    assert done["status"] == "approved"
    assert "production label" in done["final_answer"]

    follow = client.get("/threads/stream-1/state")
    assert follow.status_code == 200
    assert follow.json()["values"]["status"] == "approved"


def test_eval_endpoint(settings):
    client = TestClient(create_app(settings))
    response = client.post("/evals/run", json={"case_ids": ["langfuse-tracing"]})
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["case_count"] == 1
    assert report["passed_count"] == 1
    assert report["results"][0]["case_id"] == "langfuse-tracing"
    assert report["pushed"] is False

    unknown = client.post("/evals/run", json={"case_ids": ["nope"]})
    assert unknown.status_code == 404


def test_force_reject_revision_cap_over_http(settings):
    client = TestClient(create_app(settings))
    response = client.post(
        "/threads/reject-1/invoke",
        json={
            "task": "How does a golden dataset rubric score completeness and fact adherence?",
            "force_reject": True,
            "max_revisions": 1,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "max_revisions_reached"
    assert body["revision_count"] == 1
    assert body["route_history"].count("writer") == 2


def _parse_sse(raw: str) -> list[dict]:
    events = []
    for block in raw.split("\n\n"):
        if not block.strip():
            continue
        event = "message"
        data = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data += line.split(":", 1)[1].strip()
        events.append({"event": event, "data": json.loads(data)})
    return events
