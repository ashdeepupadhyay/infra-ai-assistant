"""FastAPI service exposing /health, /search, and /ask (auto Swagger UI at /docs)."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException
from openai import APIError, APIStatusError
from pydantic import BaseModel, Field

from step2_rag.answer import AskResponse, answer_question
from step2_rag.config import get_settings
from step2_rag.retriever import HybridRetriever, SearchMode, SearchResponse


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000, examples=["max_fails=3 fail_timeout"])
    mode: SearchMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)


class AskRequest(BaseModel):
    question: str = Field(
        min_length=2,
        max_length=1000,
        examples=["Explain what Nginx max_fails=3 and fail_timeout=5s do."],
    )
    mode: SearchMode = "hybrid"
    top_k: int = Field(default=4, ge=1, le=10)
    model: str | None = Field(
        default=None,
        description="Optional model override (omit or leave null to use default MODEL).",
        examples=[None],
    )


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    return HybridRetriever(settings=get_settings())


RetrieverDep = Annotated[HybridRetriever, Depends(get_retriever)]

app = FastAPI(
    title="Infra Docs AI Assistant — Step 2 (Hybrid RAG)",
    version="0.1.0",
    description="pgvector + Postgres FTS + Reciprocal Rank Fusion with file:line citations.",
)


@app.get("/health")
def health(retriever: RetrieverDep) -> dict:
    try:
        stats = retriever.store.ping()
        return {"embed_model": retriever.settings.embed_model, **stats}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unreachable: {exc}") from exc


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, retriever: RetrieverDep) -> SearchResponse:
    return retriever.search(req.query, mode=req.mode, top_k=req.top_k)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, retriever: RetrieverDep) -> AskResponse:
    try:
        return answer_question(
            req.question,
            retriever,
            settings=retriever.settings,
            mode=req.mode,
            top_k=req.top_k,
            model=req.model,
        )
    except APIStatusError as exc:
        status = 404 if exc.status_code == 404 else 502
        raise HTTPException(status_code=status, detail=f"LLM backend error: {exc.message}") from exc
    except APIError as exc:
        raise HTTPException(status_code=502, detail=f"LLM backend error: {exc}") from exc
