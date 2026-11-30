"""Golden dataset loader."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    id: str
    task: str
    expected_topics: list[str] = Field(default_factory=list)
    expected_citations: list[str] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    max_latency_ms: float = 5000
    max_revisions: int = 2


def load_dataset(path: Path) -> list[EvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Eval dataset must be a list: {path}")
    return [EvalCase.model_validate(item) for item in raw]
