"""Deterministic transitions.

The supervisor model may propose any legal agent. ``apply_guards`` keeps the
pipeline ordered: research, then analysis, then a draft, then a bounded
revision loop owned by the reviewer. The model cannot skip ahead or exceed
``max_revisions``.
"""

from __future__ import annotations

from typing import Literal

from studio.graph.state import AgentState

NextAgent = Literal["research", "analyst", "writer", "finalize"]
_ALLOWED: frozenset[str] = frozenset({"research", "analyst", "writer", "finalize"})


def policy_route(state: AgentState) -> NextAgent:
    """The single legal next node for the current state."""
    if not state.get("research_notes"):
        return "research"
    if not state.get("analysis"):
        return "analyst"
    if not state.get("draft"):
        return "writer"
    review = state.get("review") or {}
    if review.get("approved"):
        return "finalize"
    revision_count = int(state.get("revision_count") or 0)
    max_revisions = int(state.get("max_revisions") or 0)
    if not review or revision_count < max_revisions:
        return "writer"
    return "finalize"


def apply_guards(state: AgentState, proposal: str) -> NextAgent:
    """Accept the proposal only when it is the legal next step."""
    required = policy_route(state)
    if proposal not in _ALLOWED:
        return required
    if proposal != required:
        return required
    return required


def route_from_supervisor(state: AgentState) -> NextAgent:
    proposed = state.get("next_agent") or ""
    if proposed in _ALLOWED:
        return proposed  # type: ignore[return-value]
    return policy_route(state)


def route_after_review(state: AgentState) -> Literal["writer", "finalize"]:
    """Bounded writer <-> reviewer loop.

    ``revision_count`` is the number of rewrites already completed. The reviewer
    does not increment it; the writer does, on entry, when the previous review
    rejected the draft. The loop stops when the draft is approved or the count
    has reached ``max_revisions``.
    """
    review = state.get("review") or {}
    if review.get("approved"):
        return "finalize"
    revision_count = int(state.get("revision_count") or 0)
    max_revisions = int(state.get("max_revisions") or 0)
    if revision_count >= max_revisions:
        return "finalize"
    return "writer"
