"""Curated knowledge tool used by the research node.

The tool is a normal LangChain tool so callbacks record it. It does not call
the network. Snippets are the citation source for the offline model and the
golden eval set.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.tools import tool


@dataclass(frozen=True)
class Source:
    citation: str
    text: str
    keywords: tuple[str, ...]


SOURCES: tuple[Source, ...] = (
    Source(
        citation="LangGraph Persistence Guide",
        keywords=("checkpointing", "memorysaver", "sqlite", "checkpointer"),
        text=(
            "LangGraph checkpointing stores graph state so a run can resume after an "
            "interruption. MemorySaver keeps checkpoints in process memory. "
            "SQLite checkpoints persist across process restarts."
        ),
    ),
    Source(
        citation="Langfuse Tracing Docs",
        keywords=("langfuse", "callbackhandler", "tracing"),
        text=(
            "Langfuse traces capture spans, token usage, latency, and evaluation scores. "
            "CallbackHandler links LangChain runs to a trace. "
            "propagate_attributes sets session_id, user_id, and tags."
        ),
    ),
    Source(
        citation="Langfuse Prompt Management",
        keywords=("prompt versioning", "production label", "registry"),
        text=(
            "Prompt versioning assigns an immutable version and a production label. "
            "Applications fetch the production prompt and fall back to a local copy "
            "when the registry is unreachable."
        ),
    ),
    Source(
        citation="Studio Eval Notes",
        keywords=("golden dataset", "rubric", "fact adherence"),
        text=(
            "The evaluation runner executes a golden dataset through the graph. "
            "The rubric scores completeness, fact adherence, latency, and revision count."
        ),
    ),
)


def search_knowledge(query: str, *, limit: int = 3) -> list[Source]:
    """Rank sources by how many keywords appear in the query."""
    haystack = query.casefold()
    ranked: list[tuple[int, str, Source]] = []
    for source in SOURCES:
        score = sum(1 for keyword in source.keywords if keyword.casefold() in haystack)
        if score:
            ranked.append((score, source.citation, source))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    if not ranked:
        return [SOURCES[0]]
    return [source for _, _, source in ranked[:limit]]


def format_sources(sources: list[Source]) -> str:
    return "\n".join(f"- citation: {source.citation} | text: {source.text}" for source in sources)


@tool
def lookup_knowledge(query: str) -> str:
    """Retrieve curated source snippets relevant to a research query."""
    return format_sources(search_knowledge(query))
