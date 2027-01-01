"""Deterministic citation extraction and verification against retrieved context."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Matches citations like [nginx/ARTICLE.md:192-206] or [k8s/README.md:76]
_CITATION_RE = re.compile(r"\[([A-Za-z0-9_./-]+\.md(?::\d+(?:-\d+)?)?)\]")


@dataclass(frozen=True, slots=True)
class CitationCheck:
    """Result of validating every inline citation emitted by an LLM."""

    found: list[str]
    valid: list[str]
    invalid: list[str]
    has_citations: bool
    citation_precision: float


def extract_citations(text: str) -> list[str]:
    """Return unique inline markdown-file citations in order of appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _CITATION_RE.finditer(text):
        cite = match.group(1)
        if cite not in seen:
            seen.add(cite)
            ordered.append(cite)
    return ordered


def verify_citations(answer: str, allowed_citations: list[str]) -> CitationCheck:
    """Verify every inline citation matches an actual retrieved chunk.

    Allows an exact match (``nginx/ARTICLE.md:192-206``) or a file-path match
    when the model cites the filename without line numbers. Any unknown file or
    invented line range counts as invalid (hallucinated citation).
    """
    found = extract_citations(answer)
    allowed_set = set(allowed_citations)
    allowed_files = {c.split(":", 1)[0] for c in allowed_citations}

    valid: list[str] = []
    invalid: list[str] = []
    for cite in found:
        if cite in allowed_set or (":" not in cite and cite in allowed_files):
            valid.append(cite)
        else:
            invalid.append(cite)

    precision = (len(valid) / len(found)) if found else 0.0
    return CitationCheck(
        found=found,
        valid=valid,
        invalid=invalid,
        has_citations=len(found) > 0,
        citation_precision=round(precision, 4),
    )
