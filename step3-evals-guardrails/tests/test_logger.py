import json
from pathlib import Path

from step3_guardrails.logger import append_audit_log, estimate_cost_usd


def test_estimate_cost_usd() -> None:
    assert estimate_cost_usd(1000, 500) == 0.0
    # 1M input at $0.10 + 500k output at $0.40 = $0.30
    assert (
        estimate_cost_usd(1_000_000, 500_000, cost_input_per_1m=0.10, cost_output_per_1m=0.40)
        == 0.3
    )


def test_append_audit_log_strips_secrets(tmp_path: Path) -> None:
    log_file = tmp_path / "requests.jsonl"
    append_audit_log(
        log_file,
        {
            "case_id": "t1",
            "api_key": "SUPER_SECRET",
            "db_password": "NOPE",
            "latency_ms": 42.5,
        },
    )
    rows = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["case_id"] == "t1"
    assert "api_key" not in rows[0]
    assert "db_password" not in rows[0]
    assert "timestamp_utc" in rows[0]
