"""Prometheus metrics for LLM latency, TTFT, tokens, cache hit rate, guardrails, and tools."""

from __future__ import annotations

from prometheus_client import Counter, Histogram

REQUESTS_TOTAL = Counter(
    "infra_ai_requests_total",
    "Total API requests handled by endpoint and outcome status.",
    ["endpoint", "status"],
)

TTFT_SECONDS = Histogram(
    "infra_ai_ttft_seconds",
    "Time to first visible answer token in seconds.",
    ["model"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0),
)

LATENCY_SECONDS = Histogram(
    "infra_ai_latency_seconds",
    "End-to-end request latency in seconds.",
    ["endpoint", "model"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0),
)

TOKENS_TOTAL = Counter(
    "infra_ai_tokens_total",
    "Total LLM tokens consumed by direction and model.",
    ["direction", "model"],
)

CACHE_EVENTS_TOTAL = Counter(
    "infra_ai_cache_events_total",
    "Redis response cache hits and misses.",
    ["endpoint", "result"],  # hit | miss
)

GUARDRAIL_BLOCKS_TOTAL = Counter(
    "infra_ai_guardrail_blocks_total",
    "Requests blocked by input guardrails before calling the LLM.",
    ["reason"],
)

INDIRECT_INJECTIONS_STRIPPED = Counter(
    "infra_ai_indirect_injections_stripped_total",
    "Suspicious instructions stripped from retrieved documentation chunks.",
)

TOOL_CALLS_TOTAL = Counter(
    "infra_ai_tool_calls_total",
    "Agent tool calls grouped by tool name and outcome status.",
    ["tool_name", "status"],  # ok | blocked | invalid_args | timeout | error
)
