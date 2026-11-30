"""Compile the studio graph.

Topology::

    START -> supervisor
    supervisor -> research | analyst | writer | finalize
    research -> supervisor
    analyst -> supervisor
    writer -> reviewer
    reviewer -> writer | finalize
    finalize -> END

``writer -> reviewer -> writer`` is the revision loop. ``route_after_review``
stops it when the draft is approved or ``revision_count`` reaches
``max_revisions``.
"""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from studio.graph.model import FakeStudioChatModel
from studio.graph.nodes import build_nodes
from studio.graph.routing import route_after_review, route_from_supervisor
from studio.graph.state import AgentState
from studio.observability.prompts import PromptRegistry


def build_graph(
    *,
    model: BaseChatModel | None = None,
    prompts: PromptRegistry | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    chat_model = model or FakeStudioChatModel()
    registry = prompts or PromptRegistry.local()
    nodes = build_nodes(chat_model, registry)
    graph = StateGraph(AgentState)
    graph.add_node("supervisor", nodes["supervisor"])
    graph.add_node("research", nodes["research"])
    graph.add_node("analyst", nodes["analyst"])
    graph.add_node("writer", nodes["writer"])
    graph.add_node("reviewer", nodes["reviewer"])
    graph.add_node("finalize", nodes["finalize"])
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "research": "research",
            "analyst": "analyst",
            "writer": "writer",
            "finalize": "finalize",
        },
    )
    graph.add_edge("research", "supervisor")
    graph.add_edge("analyst", "supervisor")
    graph.add_edge("writer", "reviewer")
    graph.add_conditional_edges(
        "reviewer",
        route_after_review,
        {"writer": "writer", "finalize": "finalize"},
    )
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)
