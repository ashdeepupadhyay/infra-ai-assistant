"""Postgres + pgvector Hybrid RAG layer (used by /search, /ask/stream, AND /agent tools)."""

from __future__ import annotations

import re
import time
from typing import Any

import httpx
import psycopg
from openai import OpenAI
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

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
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-=:@/]*")


def build_fts_query(query: str) -> str:
    """Build a safe OR-joined Postgres ``to_tsquery('simple', ...)`` expression."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for tok in _TOKEN_RE.findall(query):
        low = tok.lower().strip(".,;:!?'\"")
        if not low or low in _STOPWORDS:
            continue
        for sub in re.findall(r"[a-z0-9_]+", low):
            if sub and sub not in _STOPWORDS and sub not in seen:
                seen.add(sub)
                cleaned.append(sub)
    return " | ".join(cleaned)


def rrf_merge(
    vector_ids: list[int],
    fts_ids: list[int],
    *,
    k: int = 60,
    top_n: int = 4,
) -> list[tuple[int, float, int | None, int | None]]:
    """Merge two ranked ID lists using Reciprocal Rank Fusion: sum(1 / (k + rank))."""
    scores: dict[int, float] = {}
    v_ranks: dict[int, int] = {}
    f_ranks: dict[int, int] = {}

    for rank, doc_id in enumerate(vector_ids, start=1):
        if doc_id not in v_ranks:
            v_ranks[doc_id] = rank
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    for rank, doc_id in enumerate(fts_ids, start=1):
        if doc_id not in f_ranks:
            f_ranks[doc_id] = rank
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_n]
    return [
        (doc_id, round(score, 8), v_ranks.get(doc_id), f_ranks.get(doc_id))
        for doc_id, score in ranked
    ]


class HybridRAGService:
    """Queries Postgres pgvector + FTS and merges with RRF."""

    def __init__(
        self,
        *,
        database_url: str,
        embed_base_url: str,
        embed_api_key: str,
        embed_model: str,
        embed_dim: int = 768,
        rrf_k: int = 60,
        vector_candidates: int = 20,
        fts_candidates: int = 20,
    ) -> None:
        self.database_url = database_url
        self.embed_model = embed_model
        self.embed_dim = embed_dim
        self.rrf_k = rrf_k
        self.vector_candidates = vector_candidates
        self.fts_candidates = fts_candidates
        self._embed_client = OpenAI(
            base_url=embed_base_url,
            api_key=embed_api_key,
            timeout=httpx.Timeout(timeout=30.0, connect=5.0),
            max_retries=1,
        )

    def _connect(self) -> psycopg.Connection[dict[str, Any]]:
        conn = psycopg.connect(self.database_url, row_factory=dict_row, connect_timeout=2)
        register_vector(conn)
        return conn

    def ping(self) -> dict[str, Any]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) AS chunks, COUNT(DISTINCT source_path) AS files FROM doc_chunks"
            )
            row = cur.fetchone() or {"chunks": 0, "files": 0}
            return {"ok": True, "chunks": int(row["chunks"]), "files": int(row["files"])}

    def _embed_query(self, query: str) -> list[float]:
        resp = self._embed_client.embeddings.create(model=self.embed_model, input=[query])
        vec = list(resp.data[0].embedding)
        if len(vec) != self.embed_dim:
            raise ValueError(f"Expected {self.embed_dim}-dim embedding, got {len(vec)}")
        return vec

    def search(self, query: str, *, top_k: int = 4) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        q_vec = self._embed_query(query)
        tsquery_str = build_fts_query(query)

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, source_path, heading, start_line, end_line, content,
                       (1 - (embedding <=> %s::vector)) AS score
                FROM doc_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (q_vec, q_vec, max(self.vector_candidates, top_k)),
            )
            vec_rows = cur.fetchall()

            fts_rows: list[dict[str, Any]] = []
            if tsquery_str:
                cur.execute(
                    """
                    SELECT id, source_path, heading, start_line, end_line, content,
                           ts_rank_cd(tsv, to_tsquery('simple', %s), 32) AS score
                    FROM doc_chunks
                    WHERE tsv @@ to_tsquery('simple', %s)
                    ORDER BY score DESC, id ASC
                    LIMIT %s
                    """,
                    (tsquery_str, tsquery_str, max(self.fts_candidates, top_k)),
                )
                fts_rows = cur.fetchall()

        hit_map: dict[int, dict[str, Any]] = {}
        for r in vec_rows:
            hit_map[int(r["id"])] = r
        for r in fts_rows:
            hit_map[int(r["id"])] = r

        fused = rrf_merge(
            [int(r["id"]) for r in vec_rows],
            [int(r["id"]) for r in fts_rows],
            k=self.rrf_k,
            top_n=top_k,
        )
        hits = []
        for doc_id, rrf_score, v_rank, f_rank in fused:
            row = hit_map[doc_id]
            hits.append(
                {
                    "id": doc_id,
                    "source_path": row["source_path"],
                    "heading": row["heading"],
                    "start_line": int(row["start_line"]),
                    "end_line": int(row["end_line"]),
                    "citation": f"{row['source_path']}:{row['start_line']}-{row['end_line']}",
                    "content": row["content"],
                    "score": rrf_score,
                    "vector_rank": v_rank,
                    "fts_rank": f_rank,
                }
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return hits, latency_ms

    def read_doc_section(
        self, relative_path: str, start_line: int, end_line: int
    ) -> dict[str, Any]:
        """Read overlapping indexed chunks from Postgres (works inside stateless containers!)."""
        raw = relative_path.strip()
        if raw.startswith("/") or ".." in raw.split("/") or not raw.lower().endswith(".md"):
            raise PermissionError("Blocked: invalid relative Markdown path")

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT source_path, heading, start_line, end_line, content
                FROM doc_chunks
                WHERE source_path = %s AND end_line >= %s AND start_line <= %s
                ORDER BY start_line ASC
                LIMIT 5
                """,
                (raw, start_line, end_line),
            )
            rows = cur.fetchall()
        if not rows:
            raise FileNotFoundError(f"No indexed section found for {raw}:{start_line}-{end_line}")
        combined = "\n\n---\n\n".join(
            f"[{r['source_path']}:{r['start_line']}-{r['end_line']}]\n{r['content']}" for r in rows
        )
        return {
            "source_path": raw,
            "start_line": start_line,
            "end_line": end_line,
            "content": combined,
        }
