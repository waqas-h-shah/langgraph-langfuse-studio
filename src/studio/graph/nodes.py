"""Specialist nodes.

Each node invokes a prompt | structured-output chain and returns a partial
state update. Routing decisions live in ``routing.py``; nodes do not choose
their successor except by writing the fields those predicates read.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langgraph.config import get_config

from studio.graph.schemas import (
    AnalysisOutput,
    DraftOutput,
    ResearchOutput,
    ReviewOutput,
    RouteDecision,
)
from studio.graph.state import AgentState
from studio.graph.tools import lookup_knowledge
from studio.observability.prompts import PromptRegistry, VersionedPrompt

logger = logging.getLogger("studio.graph")

Node = Callable[[AgentState], dict]


def _chain(prompt: VersionedPrompt, model: BaseChatModel, schema: type) -> Runnable:
    chat = ChatPromptTemplate.from_messages(
        [
            ("system", prompt.system),
            ("human", prompt.human),
        ]
    )
    return chat | model.with_structured_output(schema)


def _history(state: AgentState, node: str) -> list[str]:
    return [*state.get("route_history", []), node]


def build_nodes(model: BaseChatModel, prompts: PromptRegistry) -> dict[str, Node]:
    supervisor_chain = _chain(prompts.get("supervisor"), model, RouteDecision)
    research_chain = _chain(prompts.get("research"), model, ResearchOutput)
    analyst_chain = _chain(prompts.get("analyst"), model, AnalysisOutput)
    writer_chain = _chain(prompts.get("writer"), model, DraftOutput)
    reviewer_chain = _chain(prompts.get("reviewer"), model, ReviewOutput)

    def supervisor_node(state: AgentState) -> dict:
        from studio.graph.routing import apply_guards

        config = get_config()
        review = state.get("review") or {}
        revision_count = int(state.get("revision_count") or 0)
        max_revisions = int(state.get("max_revisions") or 0)
        complete = bool(state.get("draft")) and (
            bool(review.get("approved")) or (bool(review) and revision_count >= max_revisions)
        )
        decision: RouteDecision = supervisor_chain.invoke(
            {
                "task": state.get("task", ""),
                "has_research": str(bool(state.get("research_notes"))).lower(),
                "has_analysis": str(bool(state.get("analysis"))).lower(),
                "has_draft": str(bool(state.get("draft"))).lower(),
                "review_approved": str(bool(review.get("approved"))).lower(),
                "revision_count": str(revision_count),
                "max_revisions": str(max_revisions),
                "all_stages_complete": str(complete).lower(),
            },
            config=config,
        )
        guarded = apply_guards(state, decision.next_agent)
        if guarded != decision.next_agent:
            logger.info("supervisor proposal %s overridden to %s", decision.next_agent, guarded)
        hop = f"{decision.next_agent}->{guarded}"
        return {
            "proposed_agent": decision.next_agent,
            "next_agent": guarded,
            "route_history": _history(state, "supervisor"),
            "decisions": [*state.get("decisions", []), hop],
            "messages": [AIMessage(content=f"{hop}: {decision.rationale}", name="supervisor")],
        }

    def research_node(state: AgentState) -> dict:
        config = get_config()
        knowledge = lookup_knowledge.invoke({"query": state.get("task", "")}, config=config)
        result: ResearchOutput = research_chain.invoke(
            {"task": state.get("task", ""), "knowledge": knowledge},
            config=config,
        )
        return {
            "research_notes": result.notes,
            "citations": result.citations,
            "route_history": _history(state, "research"),
            "messages": [AIMessage(content=result.summary, name="research")],
        }

    def analyst_node(state: AgentState) -> dict:
        config = get_config()
        notes = "\n".join(f"- {note}" for note in state.get("research_notes", [])) or "- none"
        citations = "\n".join(f"- {item}" for item in state.get("citations", [])) or "- none"
        result: AnalysisOutput = analyst_chain.invoke(
            {"task": state.get("task", ""), "notes": notes, "citations": citations},
            config=config,
        )
        analysis = "\n".join(
            [
                result.recommendation,
                *[f"- {finding}" for finding in result.findings],
                *[f"Risk: {risk}" for risk in result.risks],
            ]
        )
        return {
            "analysis": analysis,
            "route_history": _history(state, "analyst"),
            "messages": [AIMessage(content=result.recommendation, name="analyst")],
        }

    def writer_node(state: AgentState) -> dict:
        config = get_config()
        review = state.get("review") or {}
        rejected = bool(review) and not bool(review.get("approved"))
        revision_count = int(state.get("revision_count") or 0) + (1 if rejected else 0)
        notes = "\n".join(f"- {note}" for note in state.get("research_notes", [])) or "- none"
        citations = "\n".join(f"- {item}" for item in state.get("citations", [])) or "- none"
        feedback = state.get("feedback") or "none"
        result: DraftOutput = writer_chain.invoke(
            {
                "task": state.get("task", ""),
                "analysis": state.get("analysis") or "none",
                "notes": notes,
                "citations": citations,
                "feedback": feedback,
                "revision_count": str(revision_count),
            },
            config=config,
        )
        return {
            "draft": result.body,
            "revision_count": revision_count,
            "route_history": _history(state, "writer"),
            "messages": [AIMessage(content=result.title, name="writer")],
        }

    def reviewer_node(state: AgentState) -> dict:
        config = get_config()
        force_reject = bool((config.get("configurable") or {}).get("force_reject"))
        citations = "\n".join(f"- {item}" for item in state.get("citations", [])) or "- none"
        result: ReviewOutput = reviewer_chain.invoke(
            {
                "task": state.get("task", ""),
                "draft": state.get("draft") or "",
                "citations": citations,
                "force_reject": str(force_reject).lower(),
            },
            config=config,
        )
        if force_reject and result.approved:
            result = result.model_copy(
                update={
                    "approved": False,
                    "feedback": "Revision required by force_reject policy.",
                    "required_fixes": ["force_reject"],
                }
            )
        return {
            "review": result.model_dump(),
            "feedback": "" if result.approved else result.feedback,
            "route_history": _history(state, "reviewer"),
            "messages": [
                AIMessage(
                    content=(
                        f"approved={str(result.approved).lower()} "
                        f"completeness={result.completeness:.2f}"
                    ),
                    name="reviewer",
                )
            ],
        }

    def finalize_node(state: AgentState) -> dict:
        review = state.get("review") or {}
        revision_count = int(state.get("revision_count") or 0)
        max_revisions = int(state.get("max_revisions") or 0)
        if review.get("approved"):
            status = "approved"
        elif revision_count >= max_revisions:
            status = "max_revisions_reached"
        else:
            status = "completed"
        answer = state.get("draft") or state.get("analysis") or state.get("task", "")
        return {
            "final_answer": answer,
            "status": status,
            "route_history": _history(state, "finalize"),
            "messages": [AIMessage(content=status, name="finalize")],
        }

    return {
        "supervisor": supervisor_node,
        "research": research_node,
        "analyst": analyst_node,
        "writer": writer_node,
        "reviewer": reviewer_node,
        "finalize": finalize_node,
    }
