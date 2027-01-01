"""Environment-driven settings and safety caps for Step 4."""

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

    docs_dir: Path = Field(default=Path("/Users/ashdeepupadhyay/repos/backend-infra"))
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"
    model: str = "qwen3:1.7b"
    thinking_mode: ThinkingMode = "none"
    request_timeout_s: float = Field(default=120.0, gt=0)

    # Hard safety boundaries enforced in Python (never delegated to the prompt).
    max_steps: int = Field(default=5, ge=1, le=12)
    tool_timeout_s: float = Field(default=5.0, gt=0, le=30.0)
    max_tool_output_chars: int = Field(default=4000, ge=200, le=16000)
    log_path: Path = Field(default=Path("logs/agent_audit.jsonl"))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
