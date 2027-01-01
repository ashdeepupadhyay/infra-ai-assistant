import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from step4_agent.agent import SafeAgent
from step4_agent.config import Settings


class _FakeSDK:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        return self._responses.pop(0)


def _tool_resp(call_id: str, name: str, arguments: str) -> Any:
    tc = SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))
    msg = SimpleNamespace(content="", tool_calls=[tc])
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg)],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
    )


def _text_resp(text: str) -> Any:
    msg = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg)],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30),
    )


def test_agent_multistep_tool_loop_and_audit_log(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "nginx.md").write_text("max_fails=3 fail_timeout=5s\n", encoding="utf-8")
    log_path = tmp_path / "audit.jsonl"

    sdk = _FakeSDK(
        [
            _tool_resp("c1", "search_docs", '{"query": "max_fails"}'),
            _tool_resp(
                "c2",
                "read_doc_section",
                '{"relative_path": "nginx.md", "start_line": 1, "end_line": 1}',
            ),
            _text_resp("Use max_fails=3 and fail_timeout=5s [nginx.md:1-1]."),
        ]
    )
    settings = Settings(docs_dir=docs, log_path=log_path, max_steps=5)
    agent = SafeAgent(settings=settings, sdk_client=sdk)  # type: ignore[arg-type]

    res = agent.run("What is max_fails?")
    assert res.stop_reason == "final_answer"
    assert res.steps_taken == 3
    assert [t.tool_name for t in res.tool_trace] == ["search_docs", "read_doc_section"]
    assert all(t.status == "ok" for t in res.tool_trace)

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 3  # 2 tool_call events + 1 run_finished event


def test_agent_stops_at_max_steps_and_blocks_shell_tool(tmp_path: Path) -> None:
    log_path = tmp_path / "audit.jsonl"
    sdk = _FakeSDK(
        [
            _tool_resp("c1", "shell_exec", '{"cmd": "ls"}'),
            _tool_resp("c2", "shell_exec", '{"cmd": "whoami"}'),
        ]
    )
    settings = Settings(docs_dir=tmp_path, log_path=log_path, max_steps=2)
    agent = SafeAgent(settings=settings, sdk_client=sdk)  # type: ignore[arg-type]

    res = agent.run("Run shell")
    assert res.stop_reason == "max_steps"
    assert res.steps_taken == 2
    assert all(t.status == "blocked" for t in res.tool_trace)
