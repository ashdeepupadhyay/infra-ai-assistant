"""Live side-by-side benchmark across local Ollama (or cloud OpenAI-compat) models.

Measures:
1. Warmup load latency (recorded separately so cold-load noise doesn't pollute TTFT).
2. Streaming infra Q&A: TTFT (first answer token), TTFT (first any token including
   reasoning), total latency, decode tokens/sec, end-to-end tokens/sec, and output size.
3. Strict Pydantic structured output (`InfraDiagnostic`): attempt-1 validity, overall
   pass rate (with repair retries), avg attempts, latency, and field accuracy on
   `service` and `affected_ports`.
4. Optional thinking-ON vs reasoning_effort='none' ablation on `qwen3:1.7b`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Literal

import httpx

from step1_llm.client import LLMClient
from step1_llm.config import Settings
from step1_llm.schemas import InfraDiagnostic

DEFAULT_MODELS = ["gemma3:270m", "llama3.2:1b", "qwen3:1.7b"]

STREAM_PROMPTS: list[dict[str, str]] = [
    {
        "id": "nginx_keepalive",
        "prompt": (
            "In 3 concise bullet points, explain why Nginx upstream keepalive "
            "connections reduce latency and TIME_WAIT sockets."
        ),
    },
    {
        "id": "k8s_hpa",
        "prompt": (
            "In 3 concise bullet points, explain what Kubernetes HPA needs to "
            "autoscale a Deployment on CPU utilization."
        ),
    },
    {
        "id": "docker_oom",
        "prompt": (
            "In 3 concise bullet points, explain how to diagnose a Docker container "
            "exiting with code 137 (OOMKilled)."
        ),
    },
]

STRUCTURED_CASES: list[dict[str, Any]] = [
    {
        "id": "nginx_502_8443",
        "incident": (
            "CRITICAL: Nginx reverse proxy listening on port 8443 is returning 502 Bad Gateway "
            "to all API clients after the upstream container stopped responding. Check upstream "
            "status, verify TLS config, and inspect error.log."
        ),
        "expected_service": "nginx",
        "expected_ports": [8443],
    },
    {
        "id": "prom_scrape_9090",
        "incident": (
            "MEDIUM: Prometheus server on port 9090 stopped scraping the metrics endpoint on "
            "port 9100 after a firewall rule change blocked inbound TCP traffic. Update the "
            "security group and confirm targets are UP."
        ),
        "expected_service": "prometheus",
        "expected_ports": [9090, 9100],
    },
    {
        "id": "k8s_crashloop_8080",
        "incident": (
            "HIGH: Kubernetes Deployment payment-api pods are stuck in CrashLoopBackOff because "
            "the liveness probe on port 8080 times out before the app finishes migrating its "
            "database. Increase initialDelaySeconds and review migration speed."
        ),
        "expected_service": "kubernetes",
        "expected_ports": [8080],
    },
]

SYSTEM_PROMPT = "You are a concise senior infrastructure engineer. Answer directly without filler."


def _fetch_ollama_metadata(base_url: str) -> dict[str, dict[str, Any]]:
    """Fetch parameter size, quantization, and disk size from Ollama if available."""
    if "11434" not in base_url:
        return {}
    tags_url = base_url.split("/v1")[0].rstrip("/") + "/api/tags"
    try:
        resp = httpx.get(tags_url, timeout=5.0)
        resp.raise_for_status()
        payload = resp.json()
        return {
            m["name"]: {
                "size_mb": round(m.get("size", 0) / (1024 * 1024), 1),
                "parameter_size": m.get("details", {}).get("parameter_size"),
                "quantization": m.get("details", {}).get("quantization_level"),
                "capabilities": m.get("capabilities", []),
            }
            for m in payload.get("models", [])
        }
    except Exception:
        return {}


def _hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }
    try:
        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        mem = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
        info["cpu"] = cpu
        info["memory_gb"] = round(mem / (1024**3), 1)
    except Exception:
        pass
    return info


def _mean(values: list[float | int | None]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return round(statistics.mean(clean), 2) if clean else None


def _run_model_label(
    client: LLMClient,
    model: str,
    thinking_mode: Literal["none", "on"],
    stream_max_tokens: int,
    structured_max_tokens: int,
    include_structured: bool = True,
) -> dict[str, Any]:
    label = f"{model} (thinking={thinking_mode})"
    print(f"\n=== Benchmarking {label} ===", flush=True)

    # Warmup call so model load latency doesn't skew streaming TTFT.
    t0 = time.perf_counter()
    try:
        _, _, _ = client.chat(
            [{"role": "user", "content": "Reply with OK."}],
            model=model,
            temperature=0.0,
            max_tokens=16,
            thinking_mode=thinking_mode,
        )
    except Exception as exc:
        print(f"  [warmup failed] {exc}", flush=True)
    warmup_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    print(f"  warmup: {warmup_ms} ms", flush=True)

    stream_results: list[dict[str, Any]] = []
    for item in STREAM_PROMPTS:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["prompt"]},
        ]
        answer_chunks: list[str] = []
        metrics: dict[str, Any] = {}
        error: dict[str, Any] | None = None
        for event in client.stream_chat(
            messages,
            model=model,
            temperature=0.0,
            max_tokens=stream_max_tokens,
            thinking_mode=thinking_mode,
            include_reasoning=False,
        ):
            if event.event == "token":
                answer_chunks.append(event.data["text"])
            elif event.event == "metrics":
                metrics = event.data
            elif event.event == "error":
                error = event.data

        answer = "".join(answer_chunks).strip()
        record = {
            "prompt_id": item["id"],
            "answer_preview": answer[:180],
            "answer_chars": len(answer),
            "empty_answer": len(answer) == 0,
            "error": error,
            **metrics,
        }
        stream_results.append(record)
        print(
            f"  [stream:{item['id']}] ttft={metrics.get('ttft_ms')}ms "
            f"ttft_any={metrics.get('ttft_any_ms')}ms total={metrics.get('total_ms')}ms "
            f"tok/s={metrics.get('tokens_per_sec')} out={metrics.get('completion_tokens')} "
            f"reasoning_chars={metrics.get('reasoning_chars')} empty={record['empty_answer']} "
            f"finish={metrics.get('finish_reason')}",
            flush=True,
        )

    structured_results: list[dict[str, Any]] = []
    if include_structured:
        for case in STRUCTURED_CASES:
            try:
                res = client.generate_structured(
                    [{"role": "user", "content": case["incident"]}],
                    InfraDiagnostic,
                    model=model,
                    temperature=0.0,
                    max_tokens=structured_max_tokens,
                    thinking_mode=thinking_mode,
                    max_schema_retries=2,
                )
                service_ok = res.parsed.service == case["expected_service"]
                ports_ok = set(case["expected_ports"]).issubset(set(res.parsed.affected_ports))
                rec = {
                    "case_id": case["id"],
                    "passed": True,
                    "attempt_1_pass": res.schema_attempts == 1,
                    "schema_attempts": res.schema_attempts,
                    "used_fallback": res.used_json_object_fallback,
                    "service_ok": service_ok,
                    "ports_ok": ports_ok,
                    "total_ms": res.metrics.total_ms,
                    "completion_tokens": res.metrics.completion_tokens,
                    "reasoning_chars": res.metrics.reasoning_chars,
                    "parsed": res.parsed.model_dump(),
                }
            except Exception as exc:
                rec = {
                    "case_id": case["id"],
                    "passed": False,
                    "attempt_1_pass": False,
                    "schema_attempts": 3,
                    "service_ok": False,
                    "ports_ok": False,
                    "error": str(exc)[:300],
                }
            structured_results.append(rec)
            print(
                f"  [struct:{case['id']}] passed={rec['passed']} "
                f"att={rec['schema_attempts']} svc_ok={rec['service_ok']} "
                f"ports_ok={rec['ports_ok']} ms={rec.get('total_ms')}",
                flush=True,
            )

    summary = {
        "warmup_ms": warmup_ms,
        "stream_avg_ttft_ms": _mean([r.get("ttft_ms") for r in stream_results]),
        "stream_avg_ttft_any_ms": _mean([r.get("ttft_any_ms") for r in stream_results]),
        "stream_avg_total_ms": _mean([r.get("total_ms") for r in stream_results]),
        "stream_avg_tok_s": _mean([r.get("tokens_per_sec") for r in stream_results]),
        "stream_avg_e2e_tok_s": _mean([r.get("e2e_tokens_per_sec") for r in stream_results]),
        "stream_avg_out_tokens": _mean([r.get("completion_tokens") for r in stream_results]),
        "stream_avg_reasoning_chars": _mean([r.get("reasoning_chars") for r in stream_results]),
        "stream_empty_answers": sum(1 for r in stream_results if r["empty_answer"]),
        "stream_count": len(stream_results),
    }

    if include_structured:
        n = len(structured_results)
        summary.update(
            {
                "structured_pass_rate": round(
                    sum(1 for r in structured_results if r["passed"]) / n, 3
                ),
                "structured_attempt1_rate": round(
                    sum(1 for r in structured_results if r["attempt_1_pass"]) / n, 3
                ),
                "structured_avg_attempts": _mean(
                    [r["schema_attempts"] for r in structured_results]
                ),
                "structured_service_acc": round(
                    sum(1 for r in structured_results if r["service_ok"]) / n, 3
                ),
                "structured_ports_acc": round(
                    sum(1 for r in structured_results if r["ports_ok"]) / n, 3
                ),
                "structured_avg_ms": _mean([r.get("total_ms") for r in structured_results]),
                "structured_count": n,
            }
        )

    return {
        "label": label,
        "model": model,
        "thinking_mode": thinking_mode,
        "summary": summary,
        "stream_results": stream_results,
        "structured_results": structured_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run side-by-side LLM benchmark.")
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated model IDs to benchmark.",
    )
    parser.add_argument("--base-url", default=None, help="Override BASE_URL.")
    parser.add_argument("--api-key", default=None, help="Override API_KEY.")
    parser.add_argument("--stream-max-tokens", type=int, default=180)
    parser.add_argument("--structured-max-tokens", type=int, default=384)
    parser.add_argument(
        "--qwen-thinking-ablation",
        action="store_true",
        default=True,
        help="Also run qwen3:1.7b with thinking=on to measure reasoning overhead.",
    )
    parser.add_argument(
        "--no-qwen-thinking-ablation",
        dest="qwen_thinking_ablation",
        action="store_false",
    )
    parser.add_argument("--output", default="results/benchmark_latest.json")
    args = parser.parse_args(argv)

    overrides: dict[str, Any] = {"request_timeout_s": 180.0, "max_retries": 1}
    if args.base_url:
        overrides["base_url"] = args.base_url
    if args.api_key:
        overrides["api_key"] = args.api_key

    settings = Settings(**overrides)
    client = LLMClient(settings=settings)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    ollama_meta = _fetch_ollama_metadata(settings.base_url)

    runs: list[dict[str, Any]] = []
    for model in models:
        run = _run_model_label(
            client,
            model,
            thinking_mode="none",
            stream_max_tokens=args.stream_max_tokens,
            structured_max_tokens=args.structured_max_tokens,
            include_structured=True,
        )
        run["model_metadata"] = ollama_meta.get(model, {})
        runs.append(run)

    if args.qwen_thinking_ablation and "qwen3:1.7b" in models:
        ablation = _run_model_label(
            client,
            "qwen3:1.7b",
            thinking_mode="on",
            stream_max_tokens=args.stream_max_tokens,
            structured_max_tokens=args.structured_max_tokens,
            include_structured=False,
        )
        ablation["model_metadata"] = ollama_meta.get("qwen3:1.7b", {})
        runs.append(ablation)

    report = {
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "base_url": settings.base_url,
        "hardware": _hardware_info(),
        "stream_max_tokens": args.stream_max_tokens,
        "structured_max_tokens": args.structured_max_tokens,
        "runs": runs,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
