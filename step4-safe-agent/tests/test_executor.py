import time

from pydantic import BaseModel

from step4_agent.executor import ToolExecutor
from step4_agent.schemas import GetServiceHealthArgs, ReadDocSectionArgs


class _DummyArgs(BaseModel):
    n: int = 1


def test_executor_blocks_unknown_shell_tool() -> None:
    executor = ToolExecutor({})
    res = executor.execute("shell_exec", '{"cmd": "rm -rf /"}')
    assert res.status == "blocked"
    assert "allowlist" in res.payload["error"]


def test_executor_rejects_invalid_pydantic_args_and_ssrf_url() -> None:
    executor = ToolExecutor(
        {
            "get_service_health": (GetServiceHealthArgs, lambda args: {"ok": True}),
            "read_doc_section": (ReadDocSectionArgs, lambda args: {"ok": True}),
        }
    )
    ssrf = executor.execute("get_service_health", '{"service": "http://169.254.169.254"}')
    assert ssrf.status == "invalid_args"

    too_long = executor.execute(
        "read_doc_section",
        '{"relative_path": "nginx/README.md", "start_line": 1, "end_line": 500}',
    )
    assert too_long.status == "invalid_args"


def test_executor_enforces_per_tool_timeout_and_output_cap() -> None:
    def slow_tool(args: _DummyArgs) -> dict:
        time.sleep(0.3)
        return {"ok": True}

    def big_tool(args: _DummyArgs) -> dict:
        return {"data": "x" * 2000}

    executor = ToolExecutor(
        {"slow": (_DummyArgs, slow_tool), "big": (_DummyArgs, big_tool)},
        timeout_s=0.05,
        max_output_chars=200,
    )
    timed_out = executor.execute("slow", "{}")
    assert timed_out.status == "timeout"

    truncated = executor.execute("big", "{}").to_message_json(200)
    assert truncated.endswith("... [TRUNCATED]")
