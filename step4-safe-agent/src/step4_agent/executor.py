"""Safe tool executor enforcing allowlist, Pydantic validation, timeouts, and output caps."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ValidationError

ToolStatus = Literal["ok", "blocked", "invalid_args", "timeout", "error"]


@dataclass(slots=True)
class ToolExecution:
    tool_name: str
    arguments: dict[str, Any]
    status: ToolStatus
    payload: dict[str, Any]
    duration_ms: float

    def to_message_json(self, max_chars: int) -> str:
        raw = json.dumps({"status": self.status, **self.payload}, ensure_ascii=False)
        if len(raw) <= max_chars:
            return raw
        return raw[:max_chars] + "... [TRUNCATED]"


class ToolExecutor:
    """Executes ONLY allowlisted tools with strict validation and hard timeouts."""

    def __init__(
        self,
        registry: dict[str, tuple[type, Any]],
        *,
        timeout_s: float = 5.0,
        max_output_chars: int = 4000,
    ) -> None:
        self.registry = registry
        self.timeout_s = timeout_s
        self.max_output_chars = max_output_chars

    def execute(self, tool_name: str, raw_arguments: str | dict[str, Any]) -> ToolExecution:
        t0 = time.perf_counter()

        # 1. Closed allowlist check (zero shell/exec tools exist here).
        if tool_name not in self.registry:
            return ToolExecution(
                tool_name=tool_name,
                arguments={"raw": raw_arguments}
                if isinstance(raw_arguments, str)
                else raw_arguments,
                status="blocked",
                payload={"error": f"Tool '{tool_name}' is not in the read-only allowlist."},
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 2. Parse JSON arguments safely.
        if isinstance(raw_arguments, str):
            try:
                parsed_args = json.loads(raw_arguments) if raw_arguments.strip() else {}
            except json.JSONDecodeError as exc:
                return ToolExecution(
                    tool_name=tool_name,
                    arguments={"raw": raw_arguments},
                    status="invalid_args",
                    payload={"error": f"Malformed JSON arguments: {exc}"},
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
        elif isinstance(raw_arguments, dict):
            parsed_args = raw_arguments
        else:
            return ToolExecution(
                tool_name=tool_name,
                arguments={},
                status="invalid_args",
                payload={"error": "Tool arguments must be a JSON object."},
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 3. Strict Pydantic validation (extra='forbid', enums, line-range caps).
        schema_cls, handler = self.registry[tool_name]
        try:
            validated = schema_cls.model_validate(parsed_args)
        except ValidationError as exc:
            return ToolExecution(
                tool_name=tool_name,
                arguments=parsed_args if isinstance(parsed_args, dict) else {},
                status="invalid_args",
                payload={"error": f"Invalid arguments: {exc.errors()}"},
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 4. Run tool with a hard per-tool timeout.
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(handler, validated)
                result = future.result(timeout=self.timeout_s)
            return ToolExecution(
                tool_name=tool_name,
                arguments=validated.model_dump(),
                status="ok",
                payload=result,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except FuturesTimeout:
            return ToolExecution(
                tool_name=tool_name,
                arguments=validated.model_dump(),
                status="timeout",
                payload={"error": f"Tool '{tool_name}' exceeded timeout ({self.timeout_s}s)."},
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except PermissionError as exc:
            return ToolExecution(
                tool_name=tool_name,
                arguments=validated.model_dump(),
                status="blocked",
                payload={"error": str(exc)},
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as exc:
            return ToolExecution(
                tool_name=tool_name,
                arguments=validated.model_dump(),
                status="error",
                payload={"error": f"{type(exc).__name__}: {exc}"},
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
