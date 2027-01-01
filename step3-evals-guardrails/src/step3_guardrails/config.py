"""Environment-driven settings for Step 3 Evals & Guardrails."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ThinkingMode = Literal["none", "on"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    model: str = "qwen3:1.7b"
    thinking_mode: ThinkingMode = "none"
    request_timeout_s: float = Field(default=120.0, gt=0)

    # Cost estimation per 1M tokens (0.0 for local Ollama; override for cloud models).
    cost_input_per_1m: float = Field(default=0.0, ge=0.0)
    cost_output_per_1m: float = Field(default=0.0, ge=0.0)

    # Structured audit log output (JSONL, one event per line).
    log_path: Path = Field(default=Path("logs/requests.jsonl"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
