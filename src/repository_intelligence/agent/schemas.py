"""Pydantic schemas for Phase 4 structured agent responses."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AgentEvidenceItem(BaseModel):
    """Single piece of repository evidence supporting an agent answer."""

    file_path: str = Field(description="Repository-relative file path.")
    line_number: int | None = Field(
        default=None,
        description="Relevant 1-based source line number if known.",
    )
    symbol: str | None = Field(
        default=None,
        description="Relevant function, class, or method name if applicable.",
    )
    detail: str = Field(description="What was observed at this location.")


class AgentToolStep(BaseModel):
    """Summary of one tool call executed during agent investigation."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_summary: str
    duration_ms: float | None = Field(
        default=None,
        description="Wall-clock time spent executing this tool call.",
    )


class AgentAnswer(BaseModel):
    """Validated structured response produced by the RepoMind agent."""

    direct_answer: str = Field(
        description="Clear, concise answer to the developer's question."
    )
    investigation_summary: str = Field(
        description="Short summary of the tools and steps used to investigate."
    )
    evidence: list[AgentEvidenceItem] = Field(
        default_factory=list,
        description="Verified file paths, line numbers, and symbols observed.",
    )
    limitations: str = Field(
        default="",
        description="Static analysis limitations or remaining uncertainty, if any.",
    )


class AgentRunResult(BaseModel):
    """Complete agent run output including structured answer and tool trace."""

    answer: AgentAnswer
    steps: list[AgentToolStep] = Field(default_factory=list)
    repository_slug: str
    llm_ms: float = Field(
        default=0.0,
        description="Total milliseconds spent in LLM invocations.",
    )
    tool_ms: float = Field(
        default=0.0,
        description="Total milliseconds spent executing investigation tools.",
    )
    retrieval_ms: float = Field(
        default=0.0,
        description="Milliseconds spent building/fetching cached repository knowledge.",
    )
    total_ms: float = Field(
        default=0.0,
        description="Total wall-clock milliseconds for the ask() call.",
    )
