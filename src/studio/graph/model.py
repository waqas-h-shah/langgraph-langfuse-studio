"""Chat model factory and the deterministic offline model.

``FakeStudioChatModel`` is a real ``BaseChatModel``. It emits stable JSON for
the specialist named in the system prompt (``Agent: research`` and the rest),
fills token usage, and implements streaming plus ``with_structured_output``.
The graph, the SSE server, and the tests run against it with no API keys.

When ``MODEL_PROVIDER`` is ``openai`` or ``anthropic`` (or ``auto`` and a key
is present) the factory returns the provider chat model. Those models already
implement ``with_structured_output``, so the same nodes call either one.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, SecretStr

from studio.config import Settings
from studio.graph.schemas import (
    AnalysisOutput,
    DraftOutput,
    ResearchOutput,
    ReviewOutput,
    RouteDecision,
)

_SECTION_HEADERS = (
    "Task:",
    "Knowledge:",
    "Notes:",
    "Citations:",
    "Analysis:",
    "Feedback:",
    "Revision count:",
    "Draft:",
    "Force reject:",
    "has_research:",
    "has_analysis:",
    "has_draft:",
    "review_approved:",
    "revision_count:",
    "max_revisions:",
    "all_stages_complete:",
)


def resolve_provider(settings: Settings) -> str:
    if settings.model_provider != "auto":
        return settings.model_provider
    if settings.openai_api_key is not None:
        return "openai"
    if settings.anthropic_api_key is not None:
        return "anthropic"
    return "fake"


def build_chat_model(settings: Settings) -> BaseChatModel:
    provider = resolve_provider(settings)
    if provider == "openai":
        if settings.openai_api_key is None:
            raise ValueError("OPENAI_API_KEY is required when MODEL_PROVIDER=openai")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_model,
            api_key=_secret(settings.openai_api_key),
            temperature=0,
        )
    if provider == "anthropic":
        if settings.anthropic_api_key is None:
            raise ValueError("ANTHROPIC_API_KEY is required when MODEL_PROVIDER=anthropic")
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=settings.anthropic_model,
            api_key=_secret(settings.anthropic_api_key),
            temperature=0,
        )
    if provider == "fake":
        return FakeStudioChatModel()
    raise ValueError(f"Unknown MODEL_PROVIDER: {provider}")


def _secret(value: SecretStr) -> str:
    return value.get_secret_value()


def _text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            parts.append(str(block.get("text", "")))
    return "\n".join(parts)


def flatten_messages(messages: list[BaseMessage]) -> str:
    return "\n".join(_text(message) for message in messages)


def detect_agent(blob: str) -> str:
    for name in ("supervisor", "research", "analyst", "writer", "reviewer"):
        if f"Agent: {name}" in blob:
            return name
    return "supervisor"


def section(blob: str, header: str) -> str:
    """Return the body under ``header`` up to the next known header."""
    marker = header if header.endswith(":") else f"{header}:"
    start = blob.find(marker)
    if start < 0:
        return ""
    rest = blob[start + len(marker) :]
    if rest.startswith("\n"):
        rest = rest[1:]
    end = len(rest)
    for candidate in _SECTION_HEADERS:
        if candidate == marker:
            continue
        idx = rest.find("\n" + candidate)
        if idx != -1:
            end = min(end, idx)
    return rest[:end].strip()


def bullet_lines(text: str) -> list[str]:
    items: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("- "):
            items.append(stripped[2:].strip())
    return items


def parse_knowledge(blob: str) -> tuple[list[str], list[str]]:
    citations: list[str] = []
    notes: list[str] = []
    for line in blob.splitlines():
        stripped = line.strip()
        if not stripped.startswith("- citation:"):
            continue
        rest = stripped[len("- citation:") :].strip()
        citation, separator, text = rest.partition("| text:")
        if not separator:
            continue
        citations.append(citation.strip())
        notes.append(text.strip())
    if not notes:
        notes = ["No curated snippet matched; answer only from the task statement."]
        citations = ["Studio Knowledge Base"]
    return citations, notes


def render_agent_json(messages: list[BaseMessage]) -> str:
    blob = flatten_messages(messages)
    agent = detect_agent(blob)
    if agent == "supervisor":
        complete = "all_stages_complete: true" in blob
        decision = RouteDecision(
            next_agent="finalize" if complete else "writer",
            rationale=(
                "Stages are complete."
                if complete
                else "Eager proposal; the guard enforces stage order."
            ),
        )
        return decision.model_dump_json()
    if agent == "research":
        citations, notes = parse_knowledge(blob)
        task = section(blob, "Task:") or "the task"
        summary = f"Sourced notes for: {task}"
        return ResearchOutput(notes=notes, citations=citations, summary=summary).model_dump_json()
    if agent == "analyst":
        notes = bullet_lines(section(blob, "Notes:")) or ["No research notes were supplied."]
        task = section(blob, "Task:") or "the task"
        return AnalysisOutput(
            findings=notes,
            risks=["Source coverage is limited to the curated knowledge base."],
            recommendation=f"Answer the task from the cited notes: {task}",
        ).model_dump_json()
    if agent == "writer":
        task = section(blob, "Task:") or "Untitled memo"
        analysis = section(blob, "Analysis:")
        notes = section(blob, "Notes:")
        citations = bullet_lines(section(blob, "Citations:"))
        feedback = section(blob, "Feedback:")
        citation_block = "\n".join(f"- {item}" for item in citations) or "- none"
        title = task.splitlines()[0][:80]
        # Avoid the prompt's section headers (Task:, Notes:, Citations:) so the
        # reviewer can slice the draft back out of the rendered prompt.
        body = (
            f"# {title}\n\n"
            f"Request: {task}\n\n"
            f"Assessment:\n{analysis}\n\n"
            f"Evidence:\n{notes}\n\n"
            f"Sources:\n{citation_block}\n"
        )
        if feedback and feedback.lower() not in {"", "none"}:
            body += f"\nRevision notes:\n{feedback}\n"
        return DraftOutput(title=title, body=body, citations_used=citations).model_dump_json()
    draft = section(blob, "Draft:")
    forced = "force reject:\ntrue" in blob.casefold()
    approved = (not forced) and ("sources:" in draft.casefold()) and len(draft) > 40
    if approved:
        review = ReviewOutput(
            approved=True,
            completeness=1.0,
            fact_adherence=1.0,
            feedback="Draft answers the task and cites its sources.",
            required_fixes=[],
        )
    else:
        review = ReviewOutput(
            approved=False,
            completeness=0.45,
            fact_adherence=0.4,
            feedback="Revision required before approval.",
            required_fixes=["Strengthen citations", "Address the task directly"],
        )
    return review.model_dump_json()


def usage_for(messages: list[BaseMessage], output: str) -> dict[str, int]:
    input_tokens = max(1, sum(len(_text(message)) for message in messages) // 4)
    output_tokens = max(1, len(output) // 4)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def _strip_fence(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    body = stripped.split("\n", 1)[1] if "\n" in stripped else stripped
    return body.rsplit("```", 1)[0].strip()


def coerce_messages(value: Any) -> list[BaseMessage]:
    if isinstance(value, str):
        from langchain_core.messages import HumanMessage

        return [HumanMessage(content=value)]
    if hasattr(value, "to_messages"):
        return list(value.to_messages())
    if isinstance(value, list):
        return list(value)
    raise TypeError(f"Unsupported model input: {type(value)!r}")


class FakeStudioChatModel(BaseChatModel):
    """Deterministic local chat model. Token cost is zero."""

    model_name: str = "fake-studio-v1"

    @property
    def _llm_type(self) -> str:
        return "fake-studio"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    def bind_tools(self, tools: Any, *, tool_choice: str | None = None, **kwargs: Any) -> Runnable:
        del tools, tool_choice, kwargs
        return self

    def with_structured_output(
        self,
        schema: dict[str, Any] | type[Any],
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable:
        del kwargs
        model = self

        def _invoke(payload: Any, config: Any = None) -> Any:
            message = model.invoke(coerce_messages(payload), config=config)
            content = (
                message.content if isinstance(message.content, str) else json.dumps(message.content)
            )
            try:
                data = json.loads(_strip_fence(content))
                parsed: Any
                if isinstance(schema, type) and issubclass(schema, BaseModel):
                    parsed = schema.model_validate(data)
                else:
                    parsed = data
                error = None
            except Exception as exc:  # returned via include_raw; otherwise raised
                parsed = None
                error = exc
                if not include_raw:
                    raise
            if include_raw:
                return {"raw": message, "parsed": parsed, "parsing_error": error}
            return parsed

        return RunnableLambda(_invoke)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, kwargs
        text = render_agent_json(messages)
        if run_manager is not None:
            run_manager.on_llm_new_token(text)
        message = AIMessage(
            content=text,
            usage_metadata=usage_for(messages, text),
            response_metadata={"model_name": self.model_name},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ):
        del stop, kwargs
        text = render_agent_json(messages)
        size = 24
        for index in range(0, len(text), size):
            part = text[index : index + size]
            chunk = ChatGenerationChunk(
                message=AIMessageChunk(
                    content=part,
                    response_metadata={"model_name": self.model_name},
                )
            )
            if run_manager is not None:
                run_manager.on_llm_new_token(part, chunk=chunk)
            yield chunk
