from studio.graph.tools import format_sources, lookup_knowledge, search_knowledge


def test_knowledge_search_ranks_keyword_hits():
    hits = search_knowledge("Explain prompt versioning and the production label")
    assert hits[0].citation == "Langfuse Prompt Management"
    rendered = format_sources(hits)
    assert rendered.startswith("- citation: Langfuse Prompt Management")
    tool_output = lookup_knowledge.invoke({"query": "MemorySaver SQLite checkpointing"})
    assert "LangGraph Persistence Guide" in tool_output
