"""Strict Pydantic tool-argument schemas and agent result envelopes."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

AllowedService = Literal["ollama", "postgres", "api"]


class SearchDocsArgs(BaseModel):
    """Arguments for the read-only ``search_docs`` tool."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=2, max_length=200, description="Keywords to search for.")
    max_results: int = Field(default=5, ge=1, le=10)


class ReadDocSectionArgs(BaseModel):
    """Arguments for the read-only ``read_doc_section`` tool."""

    model_config = ConfigDict(extra="forbid")

    relative_path: str = Field(
        min_length=1,
        max_length=200,
        description="Relative Markdown path inside DOCS_DIR, e.g. nginx/ARTICLE.md.",
    )
    start_line: int = Field(default=1, ge=1, le=5000)
    end_line: int = Field(default=40, ge=1, le=5000)

    @model_validator(mode="after")
    def check_line_range(self) -> ReadDocSectionArgs:
        if self.end_line < self.start_line:
            raise ValueError("end_line must be >= start_line")
        if self.end_line - self.start_line + 1 > 80:
            raise ValueError("Requested line span exceeds max allowed (80 lines)")
        return self


class GetServiceHealthArgs(BaseModel):
    """Arguments for the read-only ``get_service_health`` tool (SSRF-safe enum)."""

    model_config = ConfigDict(extra="forbid")

    service: AllowedService = Field(description="One of the allowlisted local services.")


class ToolTraceEntry(BaseModel):
    step: int
    tool_name: str
    arguments: dict
    status: Literal["ok", "blocked", "invalid_args", "timeout", "error"]
    duration_ms: float
    result_preview: str


class AgentResult(BaseModel):
    question: str
    model: str
    answer: str
    steps_taken: int
    stop_reason: Literal["final_answer", "max_steps", "llm_error"]
    tool_trace: list[ToolTraceEntry]
    total_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
