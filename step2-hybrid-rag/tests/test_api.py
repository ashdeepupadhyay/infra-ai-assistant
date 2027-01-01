from fastapi.testclient import TestClient

from step2_rag.api import app, get_retriever
from step2_rag.retriever import SearchHit, SearchResponse


class _StubStore:
    def ping(self) -> dict:
        return {"ok": True, "chunks": 42, "files": 10}


class _StubSettings:
    embed_model = "nomic-embed-text"


class _StubRetriever:
    store = _StubStore()
    settings = _StubSettings()

    def search(self, query: str, *, mode: str = "hybrid", top_k: int = 5) -> SearchResponse:
        return SearchResponse(
            query=query,
            mode=mode,  # type: ignore[arg-type]
            latency_ms=12.5,
            hits=[
                SearchHit(
                    id=7,
                    citation="nginx/ARTICLE.md:199-210",
                    source_path="nginx/ARTICLE.md",
                    heading="Passive Health Checks",
                    start_line=199,
                    end_line=210,
                    content="max_fails=3 fail_timeout=5s",
                    score=0.0322,
                    vector_rank=2,
                    fts_rank=1,
                )
            ],
        )


def test_api_health_and_search() -> None:
    app.dependency_overrides[get_retriever] = _StubRetriever
    try:
        http = TestClient(app)

        health = http.get("/health")
        assert health.status_code == 200
        assert health.json()["chunks"] == 42

        resp = http.post("/search", json={"query": "max_fails=3", "mode": "hybrid", "top_k": 3})
        assert resp.status_code == 200
        body = resp.json()
        assert body["hits"][0]["citation"] == "nginx/ARTICLE.md:199-210"
        assert body["hits"][0]["fts_rank"] == 1
    finally:
        app.dependency_overrides.clear()
