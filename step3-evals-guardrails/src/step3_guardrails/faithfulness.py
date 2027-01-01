"""Faithfulness / groundedness checks: deterministic number check + optional LLM-as-judge."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

# Match concrete infra numbers/versions/percentages/durations (ignore trivial 0..9 single digits).
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_IGNORE_NUMBERS = frozenset({"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"})


@dataclass(frozen=True, slots=True)
class GroundingCheck:
    """Fast deterministic check catching numbers absent from the retrieved context."""

    answer_numbers: list[str]
    ungrounded_numbers: list[str]
    numeric_grounded: bool


def check_numeric_grounding(
    answer: str,
    context_text: str,
    *,
    allowed_extra: set[str] | None = None,
) -> GroundingCheck:
    """Flag multi-digit numbers, ports, or percentages not present in the context.

    Line numbers embedded in citation tags like ``[nginx/ARTICLE.md:192-206]``
    are stripped before checking so citations never trigger false positives.
    """
    stripped_answer = re.sub(r"\[[A-Za-z0-9_./-]+\.md(?::\d+(?:-\d+)?)?\]", "", answer)
    # Strip echoed <doc source="..."> tags so echoed line numbers aren't flagged as fabricated.
    stripped_answer = re.sub(r'<doc\s+source="[^"]*">|</doc>', "", stripped_answer)
    ctx_numbers = set(_NUMBER_RE.findall(context_text))
    ctx_numbers.update(_NUMBER_RE.findall(context_text.replace(",", "")))
    if allowed_extra:
        ctx_numbers.update(allowed_extra)

    found: list[str] = []
    ungrounded: list[str] = []
    seen: set[str] = set()

    for tok in _NUMBER_RE.findall(stripped_answer):
        norm = tok.replace(",", "")
        if norm in seen or norm in _IGNORE_NUMBERS:
            continue
        seen.add(norm)
        found.append(tok)
        if tok not in ctx_numbers and norm not in ctx_numbers:
            ungrounded.append(tok)

    return GroundingCheck(
        answer_numbers=found,
        ungrounded_numbers=ungrounded,
        numeric_grounded=len(ungrounded) == 0,
    )


class FaithfulnessJudgment(BaseModel):
    """Strict structured verdict returned by an optional LLM-as-judge call."""

    model_config = ConfigDict(extra="forbid")

    supported: bool = Field(description="True only if every factual claim is in the context.")
    score: float = Field(ge=0.0, le=1.0, description="0.0 (unfaithful) to 1.0 (fully grounded).")
    unsupported_claims: list[str] = Field(default_factory=list)
    reason: str = Field(min_length=3, max_length=300)


JUDGE_SYSTEM_PROMPT = (
    "You are a strict fact-checker. Compare the ANSWER against ONLY the CONTEXT. "
    "Flag any factual claim, number, port, or directive not directly supported by CONTEXT. "
    "Return ONLY valid JSON matching the schema."
)


def judge_faithfulness(
    client: OpenAI,
    *,
    model: str,
    question: str,
    context: str,
    answer: str,
    thinking_mode: str = "none",
) -> FaithfulnessJudgment:
    """Use an LLM to grade whether ``answer`` stays strictly faithful to ``context``."""
    extra_kwargs: dict[str, Any] = {"reasoning_effort": "none"} if thinking_mode == "none" else {}
    schema = FaithfulnessJudgment.model_json_schema()
    schema.setdefault("additionalProperties", False)
    schema["required"] = list(schema["properties"].keys())

    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"CONTEXT:\n{context}\n\n"
                    f"QUESTION: {question}\n\n"
                    f"ANSWER: {answer}\n\n"
                    f"JSON Schema: {schema}"
                ),
            },
        ],
        temperature=0.0,
        max_tokens=256,
        response_format={"type": "json_object"},
        **extra_kwargs,
    )
    raw = resp.choices[0].message.content or "{}"
    return FaithfulnessJudgment.model_validate_json(raw)
