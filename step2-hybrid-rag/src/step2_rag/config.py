"""Environment-driven settings for Step 2 Hybrid RAG."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ThinkingMode = Literal["none", "on"]


class Settings(BaseSettings):
    """Runtime settings loaded from env vars or a local `.env` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    docs_dir: Path = Field(
        default=Path("/Users/ashdeepupadhyay/repos/backend-infra"),
        description="Root directory containing Markdown docs to index (read-only).",
    )
    database_url: str = Field(
        default="postgresql://rag:rag@localhost:5434/infra_rag",
        description="Postgres + pgvector connection string.",
    )

    # Chat LLM (same OpenAI-compatible env vars as Step 1)
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    model: str = "qwen3:1.7b"
    thinking_mode: ThinkingMode = "none"
    request_timeout_s: float = Field(default=120.0, gt=0)

    # Embeddings endpoint (can point to local Ollama or a cloud API independently)
    embed_base_url: str = "http://localhost:11434/v1"
    embed_api_key: str = "ollama"
    embed_model: str = "nomic-embed-text"
    embed_dim: int = Field(default=768, gt=0)

    # Chunking & retrieval
    chunk_max_chars: int = Field(default=1200, ge=200)
    chunk_overlap_lines: int = Field(default=2, ge=0)
    rrf_k: int = Field(default=60, ge=1)
    vector_candidates: int = Field(default=20, ge=1)
    fts_candidates: int = Field(default=20, ge=1)
    top_k: int = Field(default=5, ge=1)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
