"""Graph state.

The compiled graph uses a ``TypedDict`` so LangGraph reducers and the
checkpointer serde stay predictable. Pydantic models validate structured node
outputs and the public API. ``messages`` is append-only via ``add_messages``.
Every other channel is last-write-wins; nodes return the full list when they
extend ``route_history`` or ``decisions``.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    task: str
    messages: Annotated[list[AnyMessage], add_messages]
    research_notes: list[str]
    citations: list[str]
    analysis: str
    draft: str
    review: dict[str, Any]
    revision_count: int
    max_revisions: int
    proposed_agent: str
    next_agent: str
    final_answer: str
    route_history: list[str]
    decisions: list[str]
    status: str
    feedback: str


def initial_state(task: str, *, max_revisions: int = 2) -> AgentState:
    """Full input for a new thread. Missing keys would skip guards."""
    cleaned = task.strip()
    if not cleaned:
        raise ValueError("task must not be empty")
    return {
        "task": cleaned,
        "messages": [HumanMessage(content=cleaned)],
        "research_notes": [],
        "citations": [],
        "analysis": "",
        "draft": "",
        "review": {},
        "revision_count": 0,
        "max_revisions": max_revisions,
        "proposed_agent": "",
        "next_agent": "",
        "final_answer": "",
        "route_history": [],
        "decisions": [],
        "status": "pending",
        "feedback": "",
    }
