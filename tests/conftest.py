"""Shared fixtures. Tests pin the offline model and never read a developer .env."""

from __future__ import annotations

import pytest
from langgraph.checkpoint.memory import MemorySaver

from studio.config import Settings
from studio.graph.builder import build_graph
from studio.graph.model import FakeStudioChatModel
from studio.graph.state import initial_state
from studio.observability.prompts import PromptRegistry
from studio.observability.tracing import TraceStore


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None,
        model_provider="fake",
        openai_api_key=None,
        anthropic_api_key=None,
        langfuse_public_key=None,
        langfuse_secret_key=None,
        checkpoint_backend="memory",
        max_revisions=2,
    )


@pytest.fixture
def prompts() -> PromptRegistry:
    return PromptRegistry.local()


@pytest.fixture
def graph(prompts: PromptRegistry):
    return build_graph(
        model=FakeStudioChatModel(),
        prompts=prompts,
        checkpointer=MemorySaver(),
    )


@pytest.fixture
def store() -> TraceStore:
    return TraceStore()


@pytest.fixture
def task() -> str:
    return "Explain LangGraph checkpointing with MemorySaver and SQLite."


@pytest.fixture
def ready_state(task: str):
    return initial_state(task, max_revisions=2)
