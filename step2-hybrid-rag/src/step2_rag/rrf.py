"""Pure-Python Reciprocal Rank Fusion (RRF) and Postgres FTS query builder.

RRF merges ranked lists that use incompatible score scales (cosine similarity
vs. Postgres ``ts_rank_cd``) using only their 1-indexed rank position:

    score(doc) = sum(1 / (k + rank_i))   for each retriever list i containing doc

Standard default ``k = 60`` dampens rank-1 outliers while rewarding documents
that rank well in *both* vector and full-text search.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "does",
        "explain",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "should",
        "show",
        "tell",
        "that",
        "the",
        "this",
        "to",
        "use",
        "using",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "you",
    }
)

# Keep alphanumeric tokens plus _, -, ., =, :, @, / used in infra configs & tags.
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-=:@/]*")


def build_fts_query(query: str) -> str:
    """Build a safe OR-joined Postgres ``to_tsquery('simple', ...)`` expression.

    Preserves exact identifiers (``max_fails=3``, ``8443``, ``v0.36.0``,
    ``SEMAPHORE_DB_DIALECT=sqlite``) while dropping English filler words so
    natural-language questions still match keyword-rich chunks.
    """
    raw_tokens = _TOKEN_RE.findall(query)
    cleaned: list[str] = []
    seen: set[str] = set()

    for tok in raw_tokens:
        low = tok.lower()
        # Strip trailing punctuation characters that break to_tsquery syntax.
        low = low.strip(".,;:!?'\"")
        if not low or low in _STOPWORDS:
            continue
        # Escape tokens for tsquery by quoting only simple safe chars -> split on syntax chars
        # that Postgres simple parser already tokenizes on.
        sub_tokens = re.findall(r"[a-z0-9_]+", low)
        for sub in sub_tokens:
            if sub and sub not in _STOPWORDS and sub not in seen:
                seen.add(sub)
                cleaned.append(sub)

    return " | ".join(cleaned)


@dataclass(frozen=True, slots=True)
class FusedResult:
    """A single merged document ID produced by Reciprocal Rank Fusion."""

    doc_id: int
    rrf_score: float
    vector_rank: int | None
    fts_rank: int | None


def reciprocal_rank_fusion(
    vector_ids: list[int],
    fts_ids: list[int],
    *,
    k: int = 60,
    top_n: int | None = None,
) -> list[FusedResult]:
    """Fuse two ranked lists of document IDs using Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}
    vec_ranks: dict[int, int] = {}
    fts_ranks: dict[int, int] = {}

    for rank, doc_id in enumerate(vector_ids, start=1):
        if doc_id not in vec_ranks:
            vec_ranks[doc_id] = rank
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    for rank, doc_id in enumerate(fts_ids, start=1):
        if doc_id not in fts_ranks:
            fts_ranks[doc_id] = rank
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    ranked = sorted(
        scores.items(),
        key=lambda item: (
            -item[1],
            min(vec_ranks.get(item[0], 10**9), fts_ranks.get(item[0], 10**9)),
            item[0],
        ),
    )

    results = [
        FusedResult(
            doc_id=doc_id,
            rrf_score=round(score, 8),
            vector_rank=vec_ranks.get(doc_id),
            fts_rank=fts_ranks.get(doc_id),
        )
        for doc_id, score in ranked
    ]
    return results[:top_n] if top_n is not None else results
