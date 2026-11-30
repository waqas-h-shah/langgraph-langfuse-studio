from studio.graph.routing import (
    apply_guards,
    policy_route,
    route_after_review,
    route_from_supervisor,
)
from studio.graph.state import initial_state


def test_policy_follows_stage_order(task="Explain checkpointing"):
    state = initial_state(task)
    assert policy_route(state) == "research"
    assert apply_guards(state, "writer") == "research"
    assert apply_guards(state, "not-an-agent") == "research"

    state["research_notes"] = ["note"]
    assert apply_guards(state, "finalize") == "analyst"

    state["analysis"] = "analysis"
    assert policy_route(state) == "writer"
    assert apply_guards(state, "writer") == "writer"


def test_policy_finalizes_when_approved_or_capped():
    state = initial_state("task")
    state["research_notes"] = ["note"]
    state["analysis"] = "analysis"
    state["draft"] = "draft"
    state["review"] = {"approved": True}
    assert policy_route(state) == "finalize"

    state["review"] = {"approved": False}
    state["revision_count"] = 2
    state["max_revisions"] = 2
    assert policy_route(state) == "finalize"
    assert route_after_review(state) == "finalize"


def test_review_loop_continues_while_revisions_remain():
    state = initial_state("task", max_revisions=2)
    state["review"] = {"approved": False}
    state["revision_count"] = 1
    assert route_after_review(state) == "writer"

    state["review"] = {"approved": True}
    assert route_after_review(state) == "finalize"


def test_route_from_supervisor_uses_guarded_field():
    state = initial_state("task")
    state["next_agent"] = "research"
    assert route_from_supervisor(state) == "research"
    state["next_agent"] = ""
    assert route_from_supervisor(state) == "research"


def test_zero_revision_budget_stops_immediately():
    state = initial_state("task", max_revisions=0)
    state["review"] = {"approved": False}
    state["revision_count"] = 0
    assert route_after_review(state) == "finalize"
