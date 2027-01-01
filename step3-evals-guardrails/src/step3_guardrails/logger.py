"""Structured JSONL audit logger for cost, latency, and guardrail events."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any


def estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    cost_input_per_1m: float = 0.0,
    cost_output_per_1m: float = 0.0,
) -> float:
    """Estimate USD cost for a single LLM call (0.0 for local Ollama)."""
    cost = (prompt_tokens / 1_000_000) * cost_input_per_1m + (
        completion_tokens / 1_000_000
    ) * cost_output_per_1m
    return round(cost, 8)


def append_audit_log(log_path: Path, event: dict[str, Any]) -> None:
    """Append one structured JSON event line — strips any accidental secret fields."""
    safe_event = {
        k: v
        for k, v in event.items()
        if "api_key" not in k.lower() and "secret" not in k.lower() and "password" not in k.lower()
    }
    record = {"timestamp_utc": dt.datetime.now(dt.UTC).isoformat(), **safe_event}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
