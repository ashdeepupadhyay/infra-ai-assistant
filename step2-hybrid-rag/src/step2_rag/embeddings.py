"""OpenAI-compatible embeddings client (Ollama nomic-embed-text by default)."""

from __future__ import annotations

import httpx
from openai import OpenAI

from step2_rag.config import Settings, get_settings


class EmbeddingClient:
    """Thin wrapper over ``/v1/embeddings`` with batching support."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        sdk_client: OpenAI | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        timeout = httpx.Timeout(timeout=self.settings.request_timeout_s, connect=10.0)
        self._client = sdk_client or OpenAI(
            base_url=self.settings.embed_base_url,
            api_key=self.settings.embed_api_key,
            timeout=timeout,
            max_retries=2,
        )

    def embed_texts(self, texts: list[str], *, batch_size: int = 32) -> list[list[float]]:
        """Embed a list of strings in batches, preserving input order."""
        if not texts:
            return []

        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            resp = self._client.embeddings.create(
                model=self.settings.embed_model,
                input=batch,
            )
            # Sort by index in case a provider returns out-of-order embeddings.
            ordered = sorted(resp.data, key=lambda item: item.index)
            for item in ordered:
                vec = list(item.embedding)
                if len(vec) != self.settings.embed_dim:
                    raise ValueError(
                        f"Embedding dimension mismatch: expected {self.settings.embed_dim}, "
                        f"got {len(vec)} from model '{self.settings.embed_model}'."
                    )
                vectors.append(vec)
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query."""
        return self.embed_texts([query])[0]
