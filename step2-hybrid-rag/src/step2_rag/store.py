"""Postgres + pgvector storage layer using psycopg3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from step2_rag.chunker import DocChunk
from step2_rag.rrf import build_fts_query


@dataclass(frozen=True, slots=True)
class StoredHit:
    """Raw search hit returned from Postgres before/after RRF fusion."""

    id: int
    source_path: str
    heading: str
    start_line: int
    end_line: int
    content: str
    raw_score: float

    @property
    def citation(self) -> str:
        return f"{self.source_path}:{self.start_line}-{self.end_line}"


class PgVectorStore:
    """Stores chunk text, generated tsvector, and pgvector embeddings."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def _connect(self) -> psycopg.Connection[dict[str, Any]]:
        conn = psycopg.connect(self.database_url, row_factory=dict_row)
        register_vector(conn)
        return conn

    def ping(self) -> dict[str, Any]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) AS chunks, COUNT(DISTINCT source_path) AS files FROM doc_chunks"
            )
            row = cur.fetchone() or {"chunks": 0, "files": 0}
            return {"ok": True, "chunks": int(row["chunks"]), "files": int(row["files"])}

    def existing_hashes(self) -> dict[tuple[str, int, int], str]:
        """Load current ``(source_path, start_line, end_line) -> content_hash`` map."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT source_path, start_line, end_line, content_hash FROM doc_chunks")
            return {
                (r["source_path"], int(r["start_line"]), int(r["end_line"])): r["content_hash"]
                for r in cur.fetchall()
            }

    def upsert_chunks(self, chunks: list[DocChunk], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return 0

        sql = """
            INSERT INTO doc_chunks (
                source_path, heading, start_line, end_line,
                content, content_hash, token_est, embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (source_path, start_line, end_line)
            DO UPDATE SET
                heading      = EXCLUDED.heading,
                content      = EXCLUDED.content,
                content_hash = EXCLUDED.content_hash,
                token_est    = EXCLUDED.token_est,
                embedding    = EXCLUDED.embedding,
                updated_at   = now()
        """
        rows = [
            (
                chunk.source_path,
                chunk.heading,
                chunk.start_line,
                chunk.end_line,
                chunk.content,
                chunk.content_hash,
                chunk.token_est,
                vec,
            )
            for chunk, vec in zip(chunks, embeddings, strict=True)
        ]
        with self._connect() as conn, conn.cursor() as cur:
            cur.executemany(sql, rows)
            conn.commit()
        return len(rows)

    def delete_stale_chunks(self, valid_keys: set[tuple[str, int, int]]) -> int:
        """Delete chunks whose source file or line span no longer exists."""
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT id, source_path, start_line, end_line FROM doc_chunks")
            stale_ids = [
                int(r["id"])
                for r in cur.fetchall()
                if (r["source_path"], int(r["start_line"]), int(r["end_line"])) not in valid_keys
            ]
            if not stale_ids:
                return 0
            cur.execute("DELETE FROM doc_chunks WHERE id = ANY(%s)", (stale_ids,))
            conn.commit()
            return len(stale_ids)

    def vector_search(self, query_embedding: list[float], *, limit: int = 20) -> list[StoredHit]:
        """Return top-``limit`` chunks ordered by cosine similarity (1 - cosine distance)."""
        sql = """
            SELECT id, source_path, heading, start_line, end_line, content,
                   (1 - (embedding <=> %s::vector)) AS score
            FROM doc_chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (query_embedding, query_embedding, limit))
            return [
                StoredHit(
                    id=int(r["id"]),
                    source_path=r["source_path"],
                    heading=r["heading"],
                    start_line=int(r["start_line"]),
                    end_line=int(r["end_line"]),
                    content=r["content"],
                    raw_score=float(r["score"]),
                )
                for r in cur.fetchall()
            ]

    def fts_search(self, query: str, *, limit: int = 20) -> list[StoredHit]:
        """Return top-``limit`` chunks using Postgres ``ts_rank_cd`` on ``tsv`` ('simple')."""
        tsquery_str = build_fts_query(query)
        if not tsquery_str:
            return []

        sql = """
            SELECT id, source_path, heading, start_line, end_line, content,
                   ts_rank_cd(tsv, to_tsquery('simple', %s), 32) AS score
            FROM doc_chunks
            WHERE tsv @@ to_tsquery('simple', %s)
            ORDER BY score DESC, id ASC
            LIMIT %s
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (tsquery_str, tsquery_str, limit))
            return [
                StoredHit(
                    id=int(r["id"]),
                    source_path=r["source_path"],
                    heading=r["heading"],
                    start_line=int(r["start_line"]),
                    end_line=int(r["end_line"]),
                    content=r["content"],
                    raw_score=float(r["score"]),
                )
                for r in cur.fetchall()
            ]
