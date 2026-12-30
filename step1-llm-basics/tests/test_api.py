from collections.abc import Iterator

from fastapi.testclient import TestClient

from step1_llm.api import app, get_client
from step1_llm.client import StructuredResult
from step1_llm.schemas import GenerationMetrics, InfraDiagnostic, StreamEvent


class _StubClient:
    def check_health(self) -> dict:
        return {"ok": True, "available_models": ["qwen3:1.7b"]}

    def stream_chat(self, *args, **kwargs) -> Iterator[StreamEvent]:
        yield StreamEvent(event="token", data={"text": "Nginx "})
        yield StreamEvent(event="token", data={"text": "8443"})
        yield StreamEvent(
            event="metrics",
            data={"model": "qwen3:1.7b", "ttft_ms": 42.0, "total_ms": 120.0},
        )
        yield StreamEvent(event="done", data={"finish_reason": "stop"})

    def generate_structured(self, *args, **kwargs) -> StructuredResult[InfraDiagnostic]:
        diag = InfraDiagnostic(
            service="nginx",
            severity="critical",
            root_cause="Upstream down",
            affected_ports=[8443],
            recommended_actions=["Restart container"],
            confidence=0.92,
        )
        metrics = GenerationMetrics(
            model="qwen3:1.7b",
            base_url="http://localhost:11434/v1",
            total_ms=300.0,
            prompt_tokens=80,
            completion_tokens=45,
        )
        return StructuredResult(
            parsed=diag,
            raw_content=diag.model_dump_json(),
            reasoning="",
            metrics=metrics,
            schema_attempts=1,
        )


def test_api_endpoints() -> None:
    app.dependency_overrides[get_client] = _StubClient
    try:
        http = TestClient(app)

        health = http.get("/health")
        assert health.status_code == 200
        assert health.json()["ok"] is True

        stream = http.post("/chat/stream", json={"prompt": "Explain Nginx keepalive"})
        assert stream.status_code == 200
        assert stream.headers["content-type"].startswith("text/event-stream")
        assert stream.headers["x-accel-buffering"] == "no"
        assert "event: token" in stream.text
        assert "Nginx " in stream.text
        assert "event: done" in stream.text

        structured = http.post("/chat/structured", json={"incident": "Nginx 502 on port 8443"})
        assert structured.status_code == 200
        body = structured.json()
        assert body["diagnostic"]["service"] == "nginx"
        assert body["diagnostic"]["affected_ports"] == [8443]
        assert body["schema_attempts"] == 1
    finally:
        app.dependency_overrides.clear()
