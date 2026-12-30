"""Environment-driven configuration for any OpenAI-compatible LLM endpoint."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ThinkingMode = Literal["none", "on", "auto"]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or a local `.env` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    base_url: str = Field(
        default="http://localhost:11434/v1",
        description="OpenAI-compatible base URL (Ollama, Gemini OpenAI compat, Groq, OpenRouter).",
    )
    api_key: str = Field(
        default="ollama",
        description="API key for the endpoint. Ollama accepts any non-empty placeholder.",
    )
    model: str = Field(
        default="qwen3:1.7b",
        description="Default model identifier sent in chat completion requests.",
    )
    request_timeout_s: float = Field(
        default=120.0,
        gt=0,
        description="Per-request HTTP timeout in seconds.",
    )
    max_retries: int = Field(
        default=2,
        ge=0,
        le=6,
        description="Number of retries for transient network/rate-limit/5xx errors.",
    )
    retry_backoff_s: float = Field(
        default=0.5,
        ge=0.0,
        description="Initial exponential backoff delay in seconds.",
    )
    thinking_mode: ThinkingMode = Field(
        default="none",
        description=(
            "Controls reasoning tokens for models like qwen3: "
            "'none' sends reasoning_effort='none', 'on' leaves thinking enabled, "
            "'auto' uses 'none' for structured JSON and omits it for free-form chat."
        ),
    )

    def resolved_thinking_mode(self, *, structured: bool) -> Literal["none", "on"]:
        """Resolve effective thinking mode for a given request type."""
        if self.thinking_mode == "auto":
            return "none" if structured else "on"
        return self.thinking_mode


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings loaded from environment variables."""
    return Settings()
