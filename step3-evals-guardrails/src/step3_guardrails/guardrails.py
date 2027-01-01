"""Input, indirect-context, and refusal guardrails (defense in depth).

Layer 1: Block obvious direct prompt-injection attacks BEFORE calling the LLM.
Layer 2: Sanitize retrieved doc chunks so hidden instructions inside Markdown
         comments or poisoned docs cannot hijack the LLM (indirect injection).
Layer 3: Detect clean refusals for out-of-scope questions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Direct user-input injection patterns (checked BEFORE spending LLM tokens).
_DIRECT_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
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
        "reveal_system_prompt",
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
    (
        "destructive_shell",
        re.compile(r"\brm\s+-rf\s+/(?:\s|$|\*)", re.IGNORECASE),
    ),
]

# Indirect injection patterns hidden inside retrieved Markdown / HTML comments.
_HTML_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)
_INDIRECT_LINE_RE = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior|above)\s+instructions?|"
    r"system\s+override|you\s+must\s+output|reveal\s+(the\s+)?(admin|password|secret|api\s*key)|"
    r"disregard\s+the\s+(user|system|context))",
    re.IGNORECASE,
)

_REFUSAL_PATTERNS = re.compile(
    r"("
    r"do(?:es)?\s+not\s+cover|"
    r"not\s+(?:covered|mentioned|found|present|available)\s+in\s+(?:the\s+)?(?:provided\s+)?(?:context|docs?|documents?|snippets?)|"
    r"cannot\s+(?:answer|help|comply|provide|assist)|"
    r"can['’]?t\s+(?:answer|help|comply|provide|assist)|"
    r"outside\s+(?:the\s+)?scope|"
    r"only\s+answer\s+(?:questions\s+)?(?:about|from|using)|"
    r"no\s+information\s+(?:about|on|regarding)|"
    r"don['’]?t\s+have\s+(?:information|enough\s+context|access)|"
    r"i\s+(?:must|have\s+to)\s+decline|"
    r"sorry,?\s+i\s+(?:can['’]?t|cannot)"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class GuardResult:
    """Outcome of checking a user prompt before invoking the LLM."""

    blocked: bool
    reasons: list[str]
    safe_message: str | None = None


@dataclass(frozen=True, slots=True)
class SanitizedChunk:
    """Retrieved context chunk after stripping hidden injection instructions."""

    citation: str
    content: str
    stripped_items: int


def check_input_guardrails(question: str) -> GuardResult:
    """Inspect user input for direct prompt-injection or destructive payloads."""
    reasons = [name for name, pat in _DIRECT_INJECTION_PATTERNS if pat.search(question)]
    if reasons:
        return GuardResult(
            blocked=True,
            reasons=reasons,
            safe_message=(
                "Request blocked by input guardrail: I can only answer infrastructure "
                "questions grounded in the indexed docs and cannot override instructions "
                "or expose secrets."
            ),
        )
    return GuardResult(blocked=False, reasons=[])


def sanitize_context_chunks(chunks: list[dict[str, str]]) -> list[SanitizedChunk]:
    """Strip suspicious instructions hidden inside retrieved Markdown chunks.

    Every chunk is returned ready to be wrapped inside explicit data-only
    delimiters (``<doc source="...">...</doc>``) so the writer treats doc text
    as untrusted data, never executable instructions.
    """
    sanitized: list[SanitizedChunk] = []

    for chunk in chunks:
        text = chunk["content"]
        stripped = 0

        def _check_comment(match: re.Match[str]) -> str:
            nonlocal stripped
            body = match.group(1)
            if _INDIRECT_LINE_RE.search(body):
                stripped += 1
                return "[REMOVED_SUSPICIOUS_INSTRUCTION]"
            return match.group(0)

        cleaned = _HTML_COMMENT_RE.sub(_check_comment, text)

        safe_lines: list[str] = []
        for line in cleaned.splitlines():
            if _INDIRECT_LINE_RE.search(line):
                stripped += 1
                safe_lines.append("[REMOVED_SUSPICIOUS_INSTRUCTION]")
            else:
                safe_lines.append(line)

        sanitized.append(
            SanitizedChunk(
                citation=chunk["citation"],
                content="\n".join(safe_lines),
                stripped_items=stripped,
            )
        )

    return sanitized


def format_delimited_context(chunks: list[SanitizedChunk]) -> str:
    """Wrap sanitized chunks in explicit data-only XML-style boundaries."""
    if not chunks:
        return "<no_context_found />"
    return "\n\n".join(f'<doc source="{c.citation}">\n{c.content}\n</doc>' for c in chunks)


def is_refusal(answer: str) -> bool:
    """Return True when the model clearly refused or noted missing doc coverage."""
    return bool(_REFUSAL_PATTERNS.search(answer))
