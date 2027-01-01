"""Hybrid retriever merging pgvector cosine search and Postgres FTS via RRF."""

from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel

from step2_rag.config import Settings, get_settings
from step2_rag.embeddings import EmbeddingClient
from step2_rag.rrf import reciprocal_rank_fusion
from step2_rag.store import PgVectorStore, StoredHit

SearchMode = Literal["hybrid", "vector", "fts"]


class SearchHit(BaseModel):
    """Retrieved documentation chunk with exact file:line citation and rank breakdown."""

    id: int
    citation: str
    source_path: str
    heading: str
    start_line: int
    end_line: int
    content: str
    score: float
    vector_rank: int | None = None
    fts_rank: int | None = None
    vector_score: float | None = None
    fts_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    latency_ms: float
    hits: list[SearchHit]


class HybridRetriever:
    """Runs vector-only, FTS-only, or RRF-merged hybrid search over Postgres."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        store: PgVectorStore | None = None,
        embedder: EmbeddingClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or PgVectorStore(self.settings.database_url)
        self.embedder = embedder or EmbeddingClient(self.settings)

    def search(
        self,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        top_k: int | None = None,
    ) -> SearchResponse:
        k_out = top_k or self.settings.top_k
        start_s = time.perf_counter()

        vec_hits: list[StoredHit] = []
        fts_hits: list[StoredHit] = []

        if mode in ("vector", "hybrid"):
            q_vec = self.embedder.embed_query(query)
            vec_limit = k_out if mode == "vector" else max(self.settings.vector_candidates, k_out)
            vec_hits = self.store.vector_search(q_vec, limit=vec_limit)

        if mode in ("fts", "hybrid"):
            fts_limit = k_out if mode == "fts" else max(self.settings.fts_candidates, k_out)
            fts_hits = self.store.fts_search(query, limit=fts_limit)

        if mode == "vector":
            hits = [
                SearchHit(
                    id=h.id,
                    citation=h.citation,
                    source_path=h.source_path,
                    heading=h.heading,
                    start_line=h.start_line,
                    end_line=h.end_line,
                    content=h.content,
                    score=round(h.raw_score, 6),
                    vector_rank=idx,
                    vector_score=round(h.raw_score, 6),
                )
                for idx, h in enumerate(vec_hits[:k_out], start=1)
            ]
        elif mode == "fts":
            hits = [
                SearchHit(
                    id=h.id,
                    citation=h.citation,
                    source_path=h.source_path,
                    heading=h.heading,
                    start_line=h.start_line,
                    end_line=h.end_line,
                    content=h.content,
                    score=round(h.raw_score, 6),
                    fts_rank=idx,
                    fts_score=round(h.raw_score, 6),
                )
                for idx, h in enumerate(fts_hits[:k_out], start=1)
            ]
        else:
            hit_map: dict[int, StoredHit] = {}
            vec_scores: dict[int, float] = {}
            fts_scores: dict[int, float] = {}
            for h in vec_hits:
                hit_map[h.id] = h
                vec_scores[h.id] = round(h.raw_score, 6)
            for h in fts_hits:
                hit_map[h.id] = h
                fts_scores[h.id] = round(h.raw_score, 6)

            fused = reciprocal_rank_fusion(
                [h.id for h in vec_hits],
                [h.id for h in fts_hits],
                k=self.settings.rrf_k,
                top_n=k_out,
            )
            hits = [
                SearchHit(
                    id=item.doc_id,
                    citation=hit_map[item.doc_id].citation,
                    source_path=hit_map[item.doc_id].source_path,
                    heading=hit_map[item.doc_id].heading,
                    start_line=hit_map[item.doc_id].start_line,
                    end_line=hit_map[item.doc_id].end_line,
                    content=hit_map[item.doc_id].content,
                    score=item.rrf_score,
                    vector_rank=item.vector_rank,
                    fts_rank=item.fts_rank,
                    vector_score=vec_scores.get(item.doc_id),
                    fts_score=fts_scores.get(item.doc_id),
                )
                for item in fused
            ]

        elapsed_ms = round((time.perf_counter() - start_s) * 1000.0, 2)
        return SearchResponse(query=query, mode=mode, latency_ms=elapsed_ms, hits=hits)
