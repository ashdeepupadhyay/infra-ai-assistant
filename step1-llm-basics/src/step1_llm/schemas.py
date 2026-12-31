"""Strict Pydantic schemas for structured outputs, metrics, and SSE events."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

InfraService = Literal[
    "nginx",
    "docker",
    "kubernetes",
    "prometheus",
    "grafana",
    "otel",
    "terraform",
    "argocd",
    "ansible",
    "ci-cd",
    "other",
]

Severity = Literal["low", "medium", "high", "critical"]


class InfraDiagnostic(BaseModel):
    """Strict schema extracted from an infrastructure incident or alert message."""

    model_config = ConfigDict(extra="forbid", strict=True)

    service: InfraService = Field(description="Primary infrastructure component involved.")
    severity: Severity = Field(description="Incident severity level.")
    root_cause: str = Field(
        min_length=3,
        max_length=300,
        description="Concise technical root cause summary.",
    )
    affected_ports: list[int] = Field(
        default_factory=list,
        description="TCP/UDP port numbers explicitly mentioned in the incident (1-65535).",
    )
    recommended_actions: list[str] = Field(
        min_length=1,
        max_length=5,
        description="Concrete ordered remediation steps.",
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Model self-assessed confidence between 0.0 and 1.0.",
    )

    @field_validator("affected_ports")
    @classmethod
    def validate_ports(cls, ports: list[int]) -> list[int]:
        for port in ports:
            if not (1 <= port <= 65535):
                raise ValueError(f"Port out of valid TCP/UDP range (1-65535): {port}")
        return ports

    @field_validator("root_cause")
    @classmethod
    def strip_root_cause(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("root_cause must contain at least 3 non-whitespace characters")
        return cleaned

    @field_validator("recommended_actions")
    @classmethod
    def strip_actions(cls, actions: list[str]) -> list[str]:
        cleaned = [a.strip() for a in actions if a.strip()]
        if not cleaned:
            raise ValueError("recommended_actions must contain at least one non-empty step")
        return cleaned


class GenerationMetrics(BaseModel):
    """Timing and token accounting captured for every LLM call."""

    model: str
    base_url: str
    ttft_ms: float | None = Field(
        default=None,
        description="Time to first visible answer token in milliseconds.",
    )
    ttft_any_ms: float | None = Field(
        default=None,
        description="Time to first emitted token (including reasoning tokens) in milliseconds.",
    )
    total_ms: float = Field(description="Total end-to-end wall-clock latency in milliseconds.")
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    reasoning_chars: int = Field(default=0, ge=0)
    answer_chars: int = Field(default=0, ge=0)
    tokens_per_sec: float | None = Field(
        default=None,
        description="Decode throughput (completion tokens divided by decode duration).",
    )
    e2e_tokens_per_sec: float | None = Field(
        default=None,
        description="End-to-end throughput (completion tokens divided by total duration).",
    )
    usage_source: Literal["api", "estimated"] = "api"
    finish_reason: str | None = None
    retries_used: int = Field(default=0, ge=0)


class StreamEvent(BaseModel):
    """Typed Server-Sent Event emitted by both CLI and FastAPI streaming endpoints."""

    event: Literal["token", "reasoning", "metrics", "error", "done"]
    data: dict[str, Any]

    def to_sse(self) -> str:
        """Serialize as standard SSE wire format."""
        import json

        return f"event: {self.event}\ndata: {json.dumps(self.data, ensure_ascii=False)}\n\n"


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> str:
    """Extract the first balanced JSON object from raw LLM output.

    Strips markdown code fences when present and ignores surrounding prose while
    respecting quoted strings and backslash escapes.
    """
    stripped = text.strip()
    if not stripped:
        raise ValueError("Empty model output; expected a JSON object.")

    fence_match = _FENCE_RE.search(stripped)
    candidate = fence_match.group(1).strip() if fence_match else stripped

    start = candidate.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in model output: {candidate[:120]!r}")

    depth = 0
    in_string = False
    escape = False

    for idx in range(start, len(candidate)):
        ch = candidate[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return candidate[start : idx + 1]

    raise ValueError("Unbalanced JSON object (missing closing '}').")
