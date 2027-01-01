"""Structured JSONL audit logger for every tool call and agent run."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any


def append_audit(log_path: Path, event: dict[str, Any]) -> None:
    """Append one JSONL record while stripping any accidental secret keys."""
    safe = {
        k: v
        for k, v in event.items()
        if "api_key" not in k.lower() and "secret" not in k.lower() and "password" not in k.lower()
    }
    record = {"timestamp_utc": dt.datetime.now(dt.UTC).isoformat(), **safe}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
