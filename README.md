# Observable Multi-Agent Studio

A stateful multi-agent application built with LangGraph, LangChain, and Langfuse. A supervisor routes work to research, analyst, writer, and reviewer specialists. The reviewer can send a draft back to the writer, and that loop is capped. Every run is checkpointed and traced. The same code path calls OpenAI or Anthropic when keys are present, and a deterministic local chat model when they are not.

The offline model is a real `BaseChatModel`. Graph execution, SSE streaming, prompt fallback, local traces, the golden-set eval, and the test suite all run with no network and no API keys.

## Graph

```mermaid
flowchart TD
  startNode([START]) --> supervisor
  supervisor -->|no research yet| research
  supervisor -->|no analysis yet| analyst
  supervisor -->|no draft yet| writer
  supervisor -->|accepted or cap reached| finalize
  research --> supervisor
  analyst --> supervisor
  writer --> reviewer
  reviewer -->|rejected and revisions remain| writer
  reviewer -->|approved or cap reached| finalize
  finalize --> endNode([END])
```

The supervisor model proposes a next step. `apply_guards` keeps the order: research, then analysis, then a draft. An eager proposal such as "skip to the writer" is replaced, and the replacement is stored on `decisions` (`writer->research`). After the writer runs, control passes to the reviewer.

`revision_count` is the number of rewrites already completed. The writer increments it when it is entered because the previous review rejected the draft. `route_after_review` sends the draft back to the writer while `revision_count < max_revisions`. On approval, or once the cap is reached, the graph finalizes. A `recursion_limit` of 50 is a backstop in front of that predicate. With the default cap of 2, a forced rejection runs the writer three times (initial draft plus two rewrites) and then stops at `max_revisions_reached`.

## Layout

```
src/studio/
  graph/            StateGraph, TypedDict state, routing, tools, fake model
  observability/    local traces, Langfuse callbacks, prompt registry, scores
  evals/            golden dataset, rubric, runner
  api/              FastAPI invoke, SSE, state, prompts, evals
prompts/            versioned YAML catalog
data/eval_dataset.json
tests/              unit and integration, all offline
```

Graph state is a `TypedDict`. `messages` uses the `add_messages` reducer. Other channels are last-write-wins, which keeps checkpoint serde boring and explicit. Specialist outputs and HTTP bodies are Pydantic models. The research node calls the LangChain tool `lookup_knowledge`, then a `prompt | model.with_structured_output(...)` chain.

## Run it

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
studio
# or: uvicorn studio.api.app:app --reload
```

`MODEL_PROVIDER=auto` selects OpenAI when `OPENAI_API_KEY` is set, otherwise Anthropic, otherwise the offline model. Leave the Langfuse keys blank to record traces in process.

```bash
curl -s localhost:8000/health
curl -s localhost:8000/prompts
curl -s -X POST localhost:8000/threads/demo/invoke \
  -H 'content-type: application/json' \
  -d '{"task":"Explain LangGraph checkpointing with MemorySaver and SQLite.","user_id":"local"}'
curl -N -X POST localhost:8000/threads/demo-stream/stream \
  -H 'content-type: application/json' \
  -d '{"task":"Explain prompt versioning, the production label, and local registry fallback."}'
curl -s localhost:8000/threads/demo/state
curl -s localhost:8000/threads/demo/trace
curl -s -X POST localhost:8000/evals/run -H 'content-type: application/json' -d '{}'
```

A finished thread is idempotent. Posting the same thread id again returns the checkpointed answer with `"cached": true`. Send `"restart": true` to delete that thread and run again. `"force_reject": true` is a debug switch: the reviewer withholds approval until `max_revisions` stops the loop.

### HTTP

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Provider, Langfuse, and checkpoint backend |
| `POST` | `/threads/{thread_id}/invoke` | Run to completion |
| `POST` | `/threads/{thread_id}/stream` | SSE node updates, then a `done` event |
| `GET` | `/threads/{thread_id}/state` | Checkpoint values and next nodes |
| `GET` | `/threads/{thread_id}/trace` | Local trace tree, tokens, cost, scores |
| `GET` | `/prompts` | Catalog names, active version, history |
| `POST` | `/evals/run` | Golden dataset. Optional `case_ids` and `push_scores` |

Stream frames look like this:

```
event: node
data: {"node":"research","update":{...}}

event: done
data: {"status":"approved","final_answer":"...","trace_id":"..."}
```

### Docker

```bash
docker compose up --build
```

The image defaults to the offline model and a SQLite checkpointer at `/app/.studio/checkpoints.sqlite`.

## Models

`build_chat_model` returns:

- `ChatOpenAI` when the provider is `openai` (requires `OPENAI_API_KEY`)
- `ChatAnthropic` when the provider is `anthropic` (requires `ANTHROPIC_API_KEY`)
- `FakeStudioChatModel` otherwise

The fake model implements `_generate`, `_stream`, `bind_tools`, and `with_structured_output`. It reads the `Agent: <name>` line in the system prompt and returns schema-valid JSON. Token usage is populated so traces have real counts. Its price in the local cost table is zero. `gpt-4o-mini` and `claude-3-5-haiku-latest` use public list prices for the local estimate only.

Provider structured output replaces that JSON parser. The nodes do not branch on which model is installed.

## Checkpoints

`CHECKPOINT_BACKEND=memory` uses `MemorySaver`. `CHECKPOINT_BACKEND=sqlite` uses `SqliteSaver` at `CHECKPOINT_PATH`. Thread id is the LangGraph `configurable.thread_id`. A second process that opens the same SQLite file can `get_state` and read the finished answer, the route, and the revision count.

## Langfuse

Set all three:

```bash
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com
```

`LANGFUSE_BASE_URL` is accepted as an alias of `LANGFUSE_HOST`.

When both keys are set, each run:

1. Builds a `Langfuse` client.
2. Enters `propagate_attributes(session_id=thread_id, user_id=..., tags=..., metadata=...)`.
3. Attaches `langfuse.langchain.CallbackHandler` next to the local recorder.
4. Can push eval scores with `create_score`, plus a `studio-golden` dataset, when `POST /evals/run` is called with `{"push_scores": true}`.

The local recorder still runs, so `GET /threads/{thread_id}/trace` shows the tree even if the Langfuse export is slow or fails. Score export failures are logged and do not fail the HTTP call. `pushed` on the eval report is true only when the dataset write succeeds.

When either key is missing, the Langfuse client is not constructed. Nothing in the process tries to reach `cloud.langfuse.com`. The local handler records chain, llm, and tool spans with latency, token counts, and cost. Eval scores are attached to that trace.

## Prompts

`prompts/*.yaml` is the offline catalog. Each file has an `active` version and an immutable `versions` list. The production label points at the active entry.

```yaml
name: research
active: "1.1.0"
versions:
  - version: "1.0.0"
    labels: ["staging"]
    system: |
      Agent: research
      ...
    human: |
      Task:
      {task}
```

`PromptRegistry.get` rules:

| Call | Source |
| --- | --- |
| `get("research")` with no Langfuse client | Active local version, `source=local` |
| `get("research", version="1.0.0")` | That local version, even if Langfuse is configured |
| `get("research")` with a Langfuse client | `client.get_prompt(name, label="production", fallback=<local system>)` |
| Remote fetch raises, or returns `is_fallback` | Active local prompt, `source=local-fallback` |
| Remote prompt has no `Agent:` line | The registry prepends one so the offline model still selects the specialist |

Langfuse text prompts use `{{variable}}`. The adapter calls `get_langchain_prompt()` so the system text matches LangChain's `{variable}` form. The human template stays local, which keeps the variable contract stable across prompt revisions. Ship a new local version by appending to `versions` and moving `active`. Promote it in Langfuse by labeling that text `production`. Pin a regression with `version=`.

`GET /prompts` lists every name, the active version, and the version history.

## Evaluation

`data/eval_dataset.json` holds four cases: checkpointing, Langfuse tracing, prompt versioning, and the golden-set rubric itself. The runner gives each case its own thread, executes the graph, and scores:

- **completeness** — fraction of `expected_topics` present in the final answer
- **fact adherence** — fraction of `expected_facts` and `expected_citations` present
- **latency** — `1` when the run is inside `max_latency_ms` (5000 in the dataset), otherwise `budget / latency`
- **revision** — `1` when `revision_count` is within the case cap

A case passes when completeness and fact adherence are at least 0.8, the revision cap holds, and latency is inside the budget. Scores are written onto the local trace. With `push_scores=true` they are also sent to Langfuse, and the case is upserted into the `studio-golden` dataset.

Offline result against `FakeStudioChatModel` (4 cases, all approved, 0 revisions):

| Metric | Aggregate |
| --- | --- |
| completeness | 1.0 |
| fact adherence | 1.0 |
| latency score | 1.0 |
| revision score | 1.0 |
| pass rate | 1.0 |

Per-case latency on this path is tens of milliseconds, well under the 5000 ms budget. Re-run with `pytest` or `POST /evals/run`.

## Tests

```bash
ruff check src tests
pytest
```

The suite covers guard ordering, conditional edges, the revision cap, `MemorySaver` and `SqliteSaver` restore, prompt versions and Langfuse fallback, local trace trees and cost, the rubric, the eval runner (including a failed Langfuse push), and the FastAPI routes including SSE. `MODEL_PROVIDER` is pinned to `fake` inside the tests. CI runs the same checks on Python 3.11 and 3.12.

## Configuration

| Variable | Default | Role |
| --- | --- | --- |
| `MODEL_PROVIDER` | `auto` | `auto`, `fake`, `openai`, `anthropic` |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | unset / `gpt-4o-mini` | OpenAI chat model |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_MODEL` | unset / `claude-3-5-haiku-latest` | Anthropic chat model |
| `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` | unset | Both required to enable Langfuse |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | Langfuse base URL |
| `MAX_REVISIONS` | `2` | Rewrite cap. `0` finalizes on the first rejection |
| `CHECKPOINT_BACKEND` | `memory` | `memory` or `sqlite` |
| `CHECKPOINT_PATH` | `.studio/checkpoints.sqlite` | SQLite file |

See `.env.example`.
