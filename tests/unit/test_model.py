from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from studio.config import Settings
from studio.graph.model import FakeStudioChatModel, build_chat_model, resolve_provider
from studio.graph.schemas import ResearchOutput, RouteDecision


def test_fake_model_streams_the_same_text_it_invokes():
    model = FakeStudioChatModel()
    messages = [
        SystemMessage(content="Agent: supervisor\nYou route the work."),
        HumanMessage(content="all_stages_complete: false"),
    ]
    invoked = model.invoke(messages)
    streamed = "".join(chunk.content for chunk in model.stream(messages))
    assert streamed == invoked.content
    assert invoked.usage_metadata["total_tokens"] > 0
    assert invoked.response_metadata["model_name"] == "fake-studio-v1"


def test_structured_research_parses_knowledge_block():
    model = FakeStudioChatModel()
    chain = ChatPromptTemplate.from_messages(
        [
            ("system", "Agent: research\nYou are the research agent."),
            ("human", "Task:\n{task}\n\nKnowledge:\n{knowledge}"),
        ]
    ) | model.with_structured_output(ResearchOutput)
    result = chain.invoke(
        {
            "task": "checkpointing",
            "knowledge": (
                "- citation: LangGraph Persistence Guide | text: MemorySaver stores checkpoints"
            ),
        }
    )
    assert isinstance(result, ResearchOutput)
    assert result.citations == ["LangGraph Persistence Guide"]
    assert "MemorySaver" in result.notes[0]


def test_structured_supervisor_proposes_writer_until_complete():
    model = FakeStudioChatModel()
    chain = ChatPromptTemplate.from_messages(
        [
            ("system", "Agent: supervisor\nYou are the supervisor agent."),
            ("human", "all_stages_complete: {flag}"),
        ]
    ) | model.with_structured_output(RouteDecision)
    early = chain.invoke({"flag": "false"})
    done = chain.invoke({"flag": "true"})
    assert early.next_agent == "writer"
    assert done.next_agent == "finalize"


def test_langfuse_base_url_alias(monkeypatch):
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://example.langfuse.test")
    monkeypatch.delenv("LANGFUSE_HOST", raising=False)
    settings = Settings(_env_file=None, model_provider="fake")
    assert settings.langfuse_host == "https://example.langfuse.test"


def test_provider_resolution_and_missing_keys():
    offline = Settings(
        _env_file=None, model_provider="auto", openai_api_key=None, anthropic_api_key=None
    )
    assert resolve_provider(offline) == "fake"
    assert isinstance(build_chat_model(offline), FakeStudioChatModel)

    openai = Settings(_env_file=None, model_provider="auto", openai_api_key="sk-test")
    assert resolve_provider(openai) == "openai"

    missing = Settings(_env_file=None, model_provider="openai", openai_api_key=None)
    try:
        build_chat_model(missing)
    except ValueError as exc:
        assert "OPENAI_API_KEY" in str(exc)
    else:
        raise AssertionError("expected a missing-key error")

    missing_anthropic = Settings(_env_file=None, model_provider="anthropic", anthropic_api_key=None)
    try:
        build_chat_model(missing_anthropic)
    except ValueError as exc:
        assert "ANTHROPIC_API_KEY" in str(exc)
    else:
        raise AssertionError("expected a missing-key error")
