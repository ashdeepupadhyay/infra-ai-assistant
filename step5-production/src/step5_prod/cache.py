"""Redis response cache with graceful degradation (fail-open if Redis is down)."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import redis

_WS_RE = re.compile(r"\s+")


def normalize_cache_key(prefix: str, model: str, text: str, top_k: int) -> str:
    """Build a deterministic Redis key ignoring case and extra whitespace."""
    normalized = _WS_RE.sub(" ", text.strip().lower())
    digest = hashlib.sha256(f"{model}|{top_k}|{normalized}".encode()).hexdigest()[:24]
    return f"infra_ai:{prefix}:{digest}"


class ResponseCache:
    """Fail-open Redis JSON cache — never crashes requests if Redis is unreachable."""

    def __init__(
        self,
        redis_url: str,
        *,
        enabled: bool = True,
        ttl_s: int = 300,
        client: Any | None = None,
    ) -> None:
        self.enabled = enabled
        self.ttl_s = ttl_s
        self._client = client
        self._redis_url = redis_url

    def _get_client(self) -> Any | None:
        if not self.enabled:
            return None
        if self._client is None:
            self._client = redis.Redis.from_url(
                self._redis_url,
                socket_connect_timeout=1.0,
                socket_timeout=1.0,
                decode_responses=True,
            )
        return self._client

    def ping(self) -> bool:
        try:
            client = self._get_client()
            return bool(client and client.ping())
        except Exception:
            return False

    def get_json(self, key: str) -> dict[str, Any] | None:
        try:
            client = self._get_client()
            if not client:
                return None
            raw = client.get(key)
            return json.loads(raw) if raw else None
        except Exception:
            return None

    def set_json(self, key: str, value: dict[str, Any]) -> None:
        try:
            client = self._get_client()
            if not client:
                return
            client.setex(key, self.ttl_s, json.dumps(value, ensure_ascii=False))
        except Exception:
            return
