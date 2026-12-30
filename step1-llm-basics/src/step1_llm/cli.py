"""CLI entrypoint for Step 1: stream chat, structured JSON extraction, and health check."""

from __future__ import annotations

import argparse
import json
import sys

from step1_llm.client import LLMClient
from step1_llm.config import Settings
from step1_llm.schemas import InfraDiagnostic

SYSTEM_PROMPT = (
    "You are a concise senior infrastructure engineer. Answer accurately using concrete "
    "flags, ports, and commands when relevant."
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="step1-llm",
        description="OpenAI-compatible LLM CLI (works with local Ollama or free cloud APIs).",
    )
    parser.add_argument("--model", default=None, help="Override MODEL env var.")
    parser.add_argument("--base-url", default=None, help="Override BASE_URL env var.")
    parser.add_argument(
        "--thinking",
        choices=("none", "on", "auto"),
        default=None,
        help="Override THINKING_MODE env var (for models like qwen3:1.7b).",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    p_stream = sub.add_parser("stream", help="Stream a response with live TTFT & tok/s stats.")
    p_stream.add_argument("prompt", help="User question or instruction.")
    p_stream.add_argument("--max-tokens", type=int, default=256)
    p_stream.add_argument("--temperature", type=float, default=0.2)
    p_stream.add_argument(
        "--show-reasoning",
        action="store_true",
        help="Print reasoning/thinking tokens to stderr in dim brackets.",
    )

    p_struct = sub.add_parser(
        "structured",
        help="Extract a strict Pydantic InfraDiagnostic JSON object from an incident description.",
    )
    p_struct.add_argument("incident", help="Incident or alert description text.")
    p_struct.add_argument("--max-tokens", type=int, default=512)
    p_struct.add_argument("--max-schema-retries", type=int, default=2)

    sub.add_parser("health", help="Check LLM endpoint reachability and list models.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    overrides = {}
    if args.model:
        overrides["model"] = args.model
    if args.base_url:
        overrides["base_url"] = args.base_url
    if args.thinking:
        overrides["thinking_mode"] = args.thinking

    settings = Settings(**overrides)
    client = LLMClient(settings=settings)

    if args.command == "health":
        print(json.dumps(client.check_health(), indent=2))
        return 0

    if args.command == "stream":
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": args.prompt},
        ]
        saw_error = False
        for event in client.stream_chat(
            messages,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            include_reasoning=args.show_reasoning,
        ):
            if event.event == "reasoning":
                sys.stderr.write(event.data["text"])
                sys.stderr.flush()
            elif event.event == "token":
                sys.stdout.write(event.data["text"])
                sys.stdout.flush()
            elif event.event == "metrics":
                m = event.data
                print("\n", file=sys.stderr)
                print(
                    f"[metrics] model={m['model']} ttft={m['ttft_ms']}ms "
                    f"ttft_any={m['ttft_any_ms']}ms total={m['total_ms']}ms "
                    f"tok/s={m['tokens_per_sec']} e2e_tok/s={m['e2e_tokens_per_sec']} "
                    f"in={m['prompt_tokens']} out={m['completion_tokens']} "
                    f"reasoning_chars={m['reasoning_chars']} usage={m['usage_source']} "
                    f"retries={m['retries_used']} finish={m['finish_reason']}",
                    file=sys.stderr,
                )
            elif event.event == "error":
                saw_error = True
                print(f"\n[error] {event.data}", file=sys.stderr)
        return 1 if saw_error else 0

    if args.command == "structured":
        result = client.generate_structured(
            [{"role": "user", "content": args.incident}],
            InfraDiagnostic,
            max_tokens=args.max_tokens,
            max_schema_retries=args.max_schema_retries,
        )
        print(result.parsed.model_dump_json(indent=2))
        print(
            f"\n[metrics] model={result.metrics.model} attempts={result.schema_attempts} "
            f"fallback={result.used_json_object_fallback} total={result.metrics.total_ms}ms "
            f"in={result.metrics.prompt_tokens} out={result.metrics.completion_tokens}",
            file=sys.stderr,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
