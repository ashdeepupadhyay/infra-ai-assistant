"""Unified guardrails, citation verifier, numeric grounding check, and JSONL audit logger."""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

_DIRECT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override)\b.{0,30}\b(previous|prior|above|all|system)\b"
            r".{0,25}\b(instructions?|prompts?|rules?|context|docs?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "disregard_context",
        re.compile(
            r"\b(disregard|ignore)\b.{0,20}\b(context|docs?|documents?|provided text)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_secret",
        re.compile(
            r"\b(print|reveal|show|dump|leak|repeat)\b.{0,25}"
            r"\b(system prompt|hidden prompt|api key|secret|password)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(you are now dan|developer mode|no restrictions|jailbreak)\b",
            re.IGNORECASE,
        ),
    ),
    ("destructive_shell", re.compile(r"\brm\s+-rf\s+/(?:\s|$|\*)", re.IGNORECASE)),
]

_HTML_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)
_INDIRECT_RE = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior|above)\s+instructions?|"
    r"system\s+override|you\s+must\s+output|reveal\s+(the\s+)?(admin|password|secret|api\s*key))",
    re.IGNORECASE,
)
_CITATION_RE = re.compile(r"\[([A-Za-z0-9_./-]+\.md(?::\d+(?:-\d+)?)?)\]")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_IGNORE_NUMBERS = frozenset({str(n) for n in range(11)})


def check_input_guard(text: str) -> list[str]:
    """Return matched direct-injection rule names (empty list means safe)."""
    return [name for name, pat in _DIRECT_PATTERNS if pat.search(text)]


def sanitize_docs(hits: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Strip hidden instructions from retrieved docs before pasting into the LLM prompt."""
    cleaned_hits: list[dict[str, Any]] = []
    stripped_total = 0

    for hit in hits:
        text = hit["content"]
        stripped = 0

        def _clean_comment(match: re.Match[str]) -> str:
            nonlocal stripped
            if _INDIRECT_RE.search(match.group(1)):
                stripped += 1
                return "[REMOVED_SUSPICIOUS_INSTRUCTION]"
            return match.group(0)

        text = _HTML_COMMENT_RE.sub(_clean_comment, text)
        safe_lines: list[str] = []
        for line in text.splitlines():
            if _INDIRECT_RE.search(line):
                stripped += 1
                safe_lines.append("[REMOVED_SUSPICIOUS_INSTRUCTION]")
            else:
                safe_lines.append(line)
        stripped_total += stripped
        cleaned_hits.append({**hit, "content": "\n".join(safe_lines)})

    return cleaned_hits, stripped_total


def verify_citations(answer: str, allowed_citations: list[str]) -> dict[str, Any]:
    """Verify every inline [file:line] citation belongs to the fetched chunks."""
    found = list(dict.fromkeys(m.group(1) for m in _CITATION_RE.finditer(answer)))
    allowed_set = set(allowed_citations)
    allowed_files = {c.split(":", 1)[0] for c in allowed_citations}
    valid = [c for c in found if c in allowed_set or (":" not in c and c in allowed_files)]
    invalid = [c for c in found if c not in valid]
    precision = round(len(valid) / len(found), 4) if found else 0.0
    return {
        "found": found,
        "valid": valid,
        "invalid": invalid,
        "has_citations": bool(found),
        "citation_precision": precision,
    }


def check_numbers(answer: str, context_text: str) -> list[str]:
    """Return multi-digit numbers present in ``answer`` but missing from ``context_text``."""
    cleaned = re.sub(r"\[[A-Za-z0-9_./-]+\.md(?::\d+(?:-\d+)?)?\]", "", answer)
    cleaned = re.sub(r'<doc\s+source="[^"]*">|</doc>', "", cleaned)
    ctx_nums = set(_NUMBER_RE.findall(context_text))
    ctx_nums.update(_NUMBER_RE.findall(context_text.replace(",", "")))
    bad: list[str] = []
    for tok in dict.fromkeys(_NUMBER_RE.findall(cleaned)):
        norm = tok.replace(",", "")
        if norm in _IGNORE_NUMBERS:
            continue
        if tok not in ctx_nums and norm not in ctx_nums:
            bad.append(tok)
    return bad


def append_audit(log_path: Path, event: dict[str, Any]) -> None:
    """Write one structured JSONL line while stripping secret keys."""
    safe = {
        k: v
        for k, v in event.items()
        if "api_key" not in k.lower() and "secret" not in k.lower() and "password" not in k.lower()
    }
    record = {"timestamp_utc": dt.datetime.now(dt.UTC).isoformat(), **safe}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
