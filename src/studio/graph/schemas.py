"""Structured outputs for each specialist."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    next_agent: Literal["research", "analyst", "writer", "finalize"]
    rationale: str


class ResearchOutput(BaseModel):
    notes: list[str] = Field(min_length=1)
    citations: list[str] = Field(min_length=1)
    summary: str


class AnalysisOutput(BaseModel):
    findings: list[str] = Field(min_length=1)
    risks: list[str] = Field(min_length=1)
    recommendation: str


class DraftOutput(BaseModel):
    title: str
    body: str
    citations_used: list[str]


class ReviewOutput(BaseModel):
    approved: bool
    completeness: float = Field(ge=0, le=1)
    fact_adherence: float = Field(ge=0, le=1)
    feedback: str
    required_fixes: list[str] = Field(default_factory=list)
