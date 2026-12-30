"""Helpers to separate reasoning/thinking tokens from visible answer tokens.

OpenAI-compatible servers emit reasoning tokens in two ways:
1. Structured field: ``message.reasoning`` / ``delta.reasoning`` (Ollama qwen3)
   or ``reasoning_content`` (DeepSeek, vLLM, SGLang).
2. Inline tags: ``<think>...</think>`` embedded inside ``content``.

These utilities handle both formats cleanly, including partial tags split across
SSE stream chunk boundaries.
"""

from __future__ import annotations

import re
from typing import Literal

Channel = Literal["answer", "reasoning"]

OPEN_TAG = "<think>"
CLOSE_TAG = "</think>"

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>(.*)$", re.DOTALL | re.IGNORECASE)


def split_thinking_text(text: str) -> tuple[str, str]:
    """Split inline ``<think>...</think>`` blocks from a complete text string.

    Returns ``(clean_answer, reasoning_text)``. Handles multiple think blocks
    and truncated responses with an unclosed ``<think>`` tag.
    """
    if not text:
        return "", ""

    reasoning_parts: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            reasoning_parts.append(inner)
        return ""

    cleaned = _THINK_BLOCK_RE.sub(_collect, text)

    unclosed = _UNCLOSED_THINK_RE.search(cleaned)
    if unclosed:
        inner = unclosed.group(1).strip()
        if inner:
            reasoning_parts.append(inner)
        cleaned = cleaned[: unclosed.start()]

    return cleaned.strip(), "\n\n".join(reasoning_parts)


def extract_reasoning_field(obj: object) -> str:
    """Read provider-specific reasoning field from a message or stream delta."""
    for attr in ("reasoning", "reasoning_content"):
        val = getattr(obj, attr, None)
        if isinstance(val, str) and val:
            return val
    # Some SDK versions place unknown fields in model_extra.
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, dict):
        for key in ("reasoning", "reasoning_content"):
            val = extra.get(key)
            if isinstance(val, str) and val:
                return val
    return ""


def _longest_tag_suffix(buffer: str, tag: str) -> int:
    """Return length of the longest suffix of ``buffer`` matching a prefix of ``tag``."""
    lower_buf = buffer.lower()
    max_len = min(len(lower_buf), len(tag) - 1)
    for length in range(max_len, 0, -1):
        if lower_buf.endswith(tag[:length]):
            return length
    return 0


class ThinkingStreamParser:
    """Incremental parser separating inline ``<think>...</think>`` tags during streaming.

    Buffers only the minimum suffix needed to avoid leaking partial tags such as
    ``<thi`` or ``</th`` onto the wrong channel.
    """

    def __init__(self) -> None:
        self._in_think = False
        self._buffer = ""

    def feed(self, chunk: str) -> list[tuple[Channel, str]]:
        """Consume a content chunk and emit ``(channel, text)`` segments."""
        if not chunk:
            return []

        self._buffer += chunk
        events: list[tuple[Channel, str]] = []

        while self._buffer:
            tag = CLOSE_TAG if self._in_think else OPEN_TAG
            channel: Channel = "reasoning" if self._in_think else "answer"
            idx = self._buffer.lower().find(tag)

            if idx != -1:
                if idx > 0:
                    events.append((channel, self._buffer[:idx]))
                self._buffer = self._buffer[idx + len(tag) :]
                self._in_think = not self._in_think
                continue

            hold = _longest_tag_suffix(self._buffer, tag)
            emit_len = len(self._buffer) - hold
            if emit_len > 0:
                events.append((channel, self._buffer[:emit_len]))
                self._buffer = self._buffer[emit_len:]
            break

        return events

    def flush(self) -> list[tuple[Channel, str]]:
        """Emit any remaining buffered characters at end-of-stream."""
        if not self._buffer:
            return []
        channel: Channel = "reasoning" if self._in_think else "answer"
        remainder = self._buffer
        self._buffer = ""
        return [(channel, remainder)]
