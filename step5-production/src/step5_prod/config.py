"""12-factor environment settings for the unified production stack."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Chat LLM (local Ollama by default; swap to Gemini/Groq/OpenRouter with 3 env vars)
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    model: str = "qwen3:1.7b"
    thinking_mode: Literal["none", "on"] = "none"
    request_timeout_s: float = Field(default=120.0, gt=0)

    # Embeddings model (independent from writer model!)
    embed_base_url: str = "http://localhost:11434/v1"
    embed_api_key: str = "ollama"
    embed_model: str = "nomic-embed-text"
    embed_dim: int = Field(default=768, gt=0)

    # Storage & cache
    database_url: str = "postgresql://rag:rag@localhost:5434/infra_rag"
    redis_url: str = "redis://localhost:6379/0"
    cache_enabled: bool = True
    cache_ttl_s: int = Field(default=300, ge=10)

    # One-shot indexer source (read-only)
    docs_dir: Path = Field(default=Path("/Users/ashdeepupadhyay/repos/backend-infra"))

    # Retrieval & safety caps
    top_k: int = Field(default=4, ge=1, le=10)
    rrf_k: int = Field(default=60, ge=1)
    vector_candidates: int = Field(default=20, ge=1)
    fts_candidates: int = Field(default=20, ge=1)
    max_steps: int = Field(default=5, ge=1, le=12)
    tool_timeout_s: float = Field(default=5.0, gt=0, le=30.0)
    max_tool_output_chars: int = Field(default=4000, ge=200, le=16000)

    # Audit log (JSONL, secret-free)
    log_path: Path = Field(default=Path("logs/prod_audit.jsonl"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
