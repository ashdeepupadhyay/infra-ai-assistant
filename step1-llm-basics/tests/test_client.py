from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import APITimeoutError, BadRequestError

from step1_llm.client import LLMClient
from step1_llm.config import Settings
from step1_llm.schemas import InfraDiagnostic


class _FakeCompletions:
    def __init__(self, behaviors: list[Any]) -> None:
        self._behaviors = list(behaviors)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        action = self._behaviors.pop(0)
        if isinstance(action, Exception):
            raise action
        if callable(action):
            return action(**kwargs)
        return action


class _FakeSDK:
    def __init__(self, behaviors: list[Any]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(behaviors))
        self.models = SimpleNamespace(
            list=lambda: SimpleNamespace(data=[SimpleNamespace(id="qwen3:1.7b")])
        )


def _chunk(
    content: str = "",
    reasoning: str = "",
    finish_reason: str | None = None,
    usage: Any = None,
) -> Any:
    delta = SimpleNamespace(content=content, reasoning=reasoning)
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)],
        usage=usage,
    )


def _response(content: str, reasoning: str = "", prompt_tokens: int = 10, comp_tokens: int = 20):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content, reasoning=reasoning),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=comp_tokens),
    )


def test_stream_chat_separates_reasoning_and_tracks_ttft() -> None:
    times = iter([0.0, 0.2, 0.5, 0.7, 1.2])  # start, reasoning, tok1, tok2, end
    chunks = [
        _chunk(reasoning="thinking..."),
        _chunk(content="Hello "),
        _chunk(content="Nginx", finish_reason="stop"),
        SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=6),
        ),
    ]
    sdk = _FakeSDK([iter(chunks)])
    client = LLMClient(
        settings=Settings(max_retries=0),
        sdk_client=sdk,  # type: ignore[arg-type]
        clock_fn=lambda: next(times),
    )

    events = list(client.stream_chat([{"role": "user", "content": "hi"}], include_reasoning=False))
    assert [e.event for e in events] == ["token", "token", "metrics", "done"]
    assert "".join(e.data["text"] for e in events if e.event == "token") == "Hello Nginx"

    metrics = next(e.data for e in events if e.event == "metrics")
    assert metrics["ttft_any_ms"] == 200.0
    assert metrics["ttft_ms"] == 500.0
    assert metrics["total_ms"] == 1200.0
    assert metrics["reasoning_chars"] == len("thinking...")
    assert metrics["completion_tokens"] == 6
    assert metrics["tokens_per_sec"] == 5.0  # (6 - 1) / (1.2 - 0.2)
    assert metrics["usage_source"] == "api"


def test_retry_on_timeout_then_succeeds() -> None:
    req = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    slept: list[float] = []
    sdk = _FakeSDK([APITimeoutError(request=req), _response("Recovered")])
    client = LLMClient(
        settings=Settings(max_retries=2, retry_backoff_s=0.1),
        sdk_client=sdk,  # type: ignore[arg-type]
        sleep_fn=slept.append,
    )

    answer, reasoning, metrics = client.chat([{"role": "user", "content": "ping"}])
    assert answer == "Recovered"
    assert reasoning == ""
    assert metrics.retries_used == 1
    assert len(slept) == 1
    assert slept[0] >= 0.1


def test_no_retry_on_bad_request_chat() -> None:
    req = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    resp = httpx.Response(400, request=req, json={"error": "bad"})
    sdk = _FakeSDK([BadRequestError("bad request", response=resp, body=None)])
    client = LLMClient(
        settings=Settings(max_retries=2, retry_backoff_s=0.1),
        sdk_client=sdk,  # type: ignore[arg-type]
    )

    with pytest.raises(BadRequestError):
        client.chat([{"role": "user", "content": "bad"}])
    assert len(sdk.chat.completions.calls) == 1


def test_stream_midstream_error_emits_error_event() -> None:
    def failing_stream():
        yield _chunk(content="partial ")
        raise RuntimeError("socket reset")

    sdk = _FakeSDK([failing_stream()])
    client = LLMClient(
        settings=Settings(max_retries=2),
        sdk_client=sdk,  # type: ignore[arg-type]
    )
    events = list(client.stream_chat([{"role": "user", "content": "hi"}]))
    assert events[0].event == "token"
    assert events[1].event == "error"
    assert events[1].data["partial_stream"] is True
    assert len(sdk.chat.completions.calls) == 1


def test_generate_structured_repairs_invalid_output() -> None:
    bad_json = (
        '{"service":"nginx","severity":"high","root_cause":"502",'
        '"affected_ports":["8443"],"recommended_actions":["Check"],"confidence":0.9}'
    )
    good_json = (
        "<think>fix port type</think>"
        '{"service":"nginx","severity":"high","root_cause":"502 Bad Gateway",'
        '"affected_ports":[8443],"recommended_actions":["Check upstream"],"confidence":0.9}'
    )
    sdk = _FakeSDK([_response(bad_json), _response(good_json, reasoning="field note")])
    client = LLMClient(
        settings=Settings(max_retries=0),
        sdk_client=sdk,  # type: ignore[arg-type]
    )

    result = client.generate_structured(
        [{"role": "user", "content": "Nginx 502 on 8443"}],
        InfraDiagnostic,
        max_schema_retries=1,
    )
    assert result.schema_attempts == 2
    assert result.parsed.affected_ports == [8443]
    assert "field note" in result.reasoning
    assert "fix port type" in result.reasoning
    assert sdk.chat.completions.calls[0]["reasoning_effort"] == "none"


def test_generate_structured_falls_back_to_json_object() -> None:
    req = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    resp = httpx.Response(400, request=req, json={"error": "json_schema unsupported"})
    good_json = (
        '{"service":"docker","severity":"medium","root_cause":"OOMKilled",'
        '"affected_ports":[],"recommended_actions":["Increase memory"],"confidence":0.85}'
    )
    sdk = _FakeSDK(
        [
            BadRequestError("unsupported", response=resp, body=None),
            _response(good_json),
        ]
    )
    client = LLMClient(
        settings=Settings(max_retries=0),
        sdk_client=sdk,  # type: ignore[arg-type]
    )

    result = client.generate_structured(
        [{"role": "user", "content": "Docker OOM"}],
        InfraDiagnostic,
    )
    assert result.used_json_object_fallback is True
    assert result.parsed.service == "docker"
    assert sdk.chat.completions.calls[1]["response_format"] == {"type": "json_object"}
