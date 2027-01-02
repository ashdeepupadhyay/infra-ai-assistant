from step5_prod.cache import ResponseCache, normalize_cache_key


class _FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    def ping(self) -> bool:
        return True

    def get(self, key: str) -> str | None:
        return self.store.get(key)

    def setex(self, key: str, ttl: int, value: str) -> None:
        self.store[key] = value


class _BrokenRedis:
    def ping(self) -> bool:
        raise ConnectionError("redis down")

    def get(self, key: str) -> str | None:
        raise ConnectionError("redis down")

    def setex(self, key: str, ttl: int, value: str) -> None:
        raise ConnectionError("redis down")


def test_normalize_cache_key_ignores_case_and_whitespace() -> None:
    k1 = normalize_cache_key("ask", "qwen3:1.7b", "What is  max_fails=3?", 4)
    k2 = normalize_cache_key("ask", "qwen3:1.7b", "  what is max_fails=3?  ", 4)
    assert k1 == k2


def test_response_cache_roundtrip_and_fail_open() -> None:
    cache = ResponseCache("redis://unused", client=_FakeRedis())
    assert cache.ping() is True
    cache.set_json("k1", {"answer": "ok"})
    assert cache.get_json("k1") == {"answer": "ok"}

    broken = ResponseCache("redis://unused", client=_BrokenRedis())
    assert broken.ping() is False
    assert broken.get_json("k1") is None
    broken.set_json("k1", {"answer": "ok"})  # must not raise
