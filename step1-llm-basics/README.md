# Step 1 — LLM API Fundamentals (`step1-llm-basics`)

A minimal, production-minded OpenAI-compatible LLM client built for local Ollama (`gemma3:270m`, `llama3.2:1b`, `qwen3:1.7b`) and swappable with free cloud APIs (Gemini, Groq, OpenRouter) via `BASE_URL`, `API_KEY`, and `MODEL`.

- Deep-dive concept notes: [notes.md](notes.md)
- Publishable Medium draft: [ARTICLE.md](ARTICLE.md)
- Raw benchmark artifact: [results/benchmark_latest.json](results/benchmark_latest.json)

## Backend Engineer's Quick Mental Model (No ML Background Needed)

If you have only *used* AI tools so far, read Step 1 like a normal backend microservice calling a slow, unpredictable HTTP dependency:

| AI Term | Backend / Infra Equivalent |
| --- | --- |
| **LLM API (`localhost:11434/v1`)** | A slow, probabilistic HTTP microservice accepting JSON over `POST` |
| **Tokens** | Text chunks (~3–4 chars each) used for limits & billing (`max_tokens` = response size cap) |
| **Context window** | Max combined request + response buffer held in memory |
| **KV prefix cache** | Like a DB prepared statement / cache for repeated prompt prefixes (e.g., system prompt) |
| **Prefill vs Decode** | *Prefill* parses/reads your input; *decode* writes the output one piece at a time |
| **TTFT** | Like HTTP **TTFB** (time until the first byte/token of the answer arrives) |
| **SSE streaming** | Chunked HTTP response pushing `event: token` pieces immediately instead of buffering |
| **Thinking tokens (`reasoning`)** | Internal scratchpad text written *before* the answer — counts toward `max_tokens` |
| **Temperature = 0** | "Pick the most likely next word" (still not 100% deterministic across runs) |
| **Structured output (`json_schema` + Pydantic)** | OpenAPI schema contract *plus* server-side DTO validation (syntax ≠ truth) |

### The 15-Line Version vs. Why This Code Has Extra Layers

Calling an LLM takes ~15 lines in a tutorial (`client.chat.completions.create(...)`). Each extra file in `src/step1_llm/` exists to solve **one real backend problem**:

- **[config.py](src/step1_llm/config.py)** — 12-factor env vars (`BASE_URL`, `API_KEY`, `MODEL`) so local Ollama and cloud APIs use the exact same code.
- **[thinking.py](src/step1_llm/thinking.py)** — Separates internal scratchpad (`reasoning` / `<think>...</think>`) from user-visible text, even across split stream chunks.
- **[schemas.py](src/step1_llm/schemas.py)** — Strict Pydantic DTO (`InfraDiagnostic`) so bad types (like `"8443"` instead of `8443`) or invalid ports (`70000`) fail loudly.
- **[client.py](src/step1_llm/client.py)** — Explicit timeouts, retries with backoff + jitter (only on transient errors), dual TTFT timing, and a repair loop that feeds Pydantic errors back to the model.
- **[api.py](src/step1_llm/api.py)** — FastAPI endpoints streaming SSE with `X-Accel-Buffering: no` (so Nginx doesn't buffer chunks).
- **[cli.py](src/step1_llm/cli.py)** & **[benchmark.py](src/step1_llm/benchmark.py)** — Terminal runner + repeatable 3-model comparison script.

### Suggested 10-Minute Reading Order

1. Start with Section 0 of [notes.md](notes.md) for intuition.
2. Skim [config.py](src/step1_llm/config.py) → [thinking.py](src/step1_llm/thinking.py) → [schemas.py](src/step1_llm/schemas.py).
3. Read [client.py](src/step1_llm/client.py) top to bottom (ignore helper details first; focus on `stream_chat` and `generate_structured`).
4. Skim [api.py](src/step1_llm/api.py) and [tests/test_client.py](tests/test_client.py) to see how it is exposed and mocked.

## What Step 1 Implements

- **OpenAI-compatible client** ([client.py](src/step1_llm/client.py)) with explicit retries, exponential backoff + jitter (only on transient errors), and per-request timeouts (`max_retries=0` inside the SDK so retry counts stay observable).
- **SSE streaming** for both CLI ([cli.py](src/step1_llm/cli.py)) and FastAPI ([api.py](src/step1_llm/api.py)), emitting typed `reasoning`, `token`, `metrics`, `error`, and `done` events with `X-Accel-Buffering: no`.
- **Dual TTFT & throughput accounting**: tracks both `ttft_any_ms` (first emitted token, including reasoning) and `ttft_ms` (first visible *answer* token), decode `tokens_per_sec`, and `e2e_tokens_per_sec`.
- **Clean `qwen3` thinking-token handling** ([thinking.py](src/step1_llm/thinking.py)): separates both structured `delta.reasoning` / `message.reasoning` fields (Ollama) and inline `<think>...</think>` tags across chunk boundaries.
- **Strict Pydantic structured outputs** ([schemas.py](src/step1_llm/schemas.py)): `response_format=json_schema` (with automatic `json_object` fallback), `strict=True` + `extra="forbid"`, JSON extraction, and validation-error repair retries.
- **Live 3-model benchmark runner** ([benchmark.py](src/step1_llm/benchmark.py)): compares `gemma3:270m`, `llama3.2:1b`, `qwen3:1.7b`, plus a `qwen3:1.7b` `thinking=on` vs `thinking=none` ablation.

## Architecture

```mermaid
flowchart LR
    U[CLI / curl / Client] --> API[FastAPI SSE API<br/>/health, /chat/stream, /chat/structured]
    U --> CLI[CLI<br/>stream, structured, health]
    API --> C[LLMClient<br/>retries + backoff + timeouts]
    CLI --> C
    C --> T[Thinking Parser<br/>reasoning field + &lt;think&gt; FSM]
    C --> S[Strict Pydantic Validator<br/>InfraDiagnostic + repair loop]
    C --> O[(OpenAI-compat Endpoint<br/>Ollama :11434/v1<br/>or Gemini / Groq / OpenRouter)]
    O --> M1[gemma3:270m Q8_0]
    O --> M2[llama3.2:1b Q8_0]
    O --> M3[qwen3:1.7b Q4_K_M]
```

## Setup & Commands

```bash
# From repo root — create local .venv (Python 3.11+ recommended)
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r step1-llm-basics/requirements-dev.txt

cd step1-llm-basics
make test        # 19 offline mocked unit tests (pytest)
make lint        # ruff check + format check
make stream      # stream an infra Q&A prompt with live metrics
make structured  # extract strict InfraDiagnostic JSON from an incident
make api         # run FastAPI SSE server on http://127.0.0.1:8000
make bench       # run live 3-model benchmark -> results/benchmark_latest.json
```

> **macOS Environment Note:** On this machine (macOS 26.2 arm64), `/opt/homebrew/bin/python3.12` (3.12.13_4) failed during `ensurepip` with a `libexpat` symbol mismatch (`_XML_SetAllocTrackerActivationThreshold` missing from `/usr/lib/libexpat.1.dylib`). Creating `.venv` with `uv`'s already-installed `cpython-3.11.15` avoided any extra download and passes all tests cleanly.

### Curl SSE Check

```bash
curl -N -X POST http://127.0.0.1:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Explain Nginx keepalive in 3 bullets.","model":"qwen3:1.7b"}'
```

## Real Benchmark Results (Apple M1, 16 GB RAM, Local Ollama)

Recorded `2026-12-30T19:42:44Z` via `make bench` (full raw data in [results/benchmark_latest.json](results/benchmark_latest.json); `stream_max_tokens=180`, `structured_max_tokens=384`, 1 warmup call per model before timing, 3 streaming prompts + 3 strict Pydantic incident cases).

### 1. Streaming Performance (3 Infra Prompts, Averages)

| Model | Params / Quant | Disk Size | Warmup (ms) | TTFT Any (ms) | TTFT Answer (ms) | Total (ms) | Decode tok/s | E2E tok/s | Avg Out Tokens | Reasoning Chars | Empty Answers |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma3:270m` (`thinking=none`) | 268.1M / `Q8_0` | 278.0 MB | 2824.19 | 101.68 | 101.68 | **961.08** | **109.34** | **99.63** | 95.33 | 0.0 | 0 / 3 |
| `llama3.2:1b` (`thinking=none`) | 1.2B / `Q8_0` | 1259.9 MB | **117.42** | **62.41** | **62.41** | 3217.42 | 43.32 | 42.81 | 137.67 | 0.0 | 0 / 3 |
| `qwen3:1.7b` (`thinking=none`) | 2.0B / `Q4_K_M` | 1296.3 MB | 189.58 | 117.36 | 117.36 | 1061.77 | 42.48 | 38.69 | **41.00** | 0.0 | 0 / 3 |
| `qwen3:1.7b` (`thinking=on`) | 2.0B / `Q4_K_M` | 1296.3 MB | 663.42 | 150.28 | **`null`** | 4507.10 | 41.11 | 39.97 | 180.00 | 873.33 | **3 / 3** |

Takeaways:
- **`gemma3:270m` KV-cache drop:** prompt 1 TTFT was `202.83 ms`, then dropped to `29.81 ms` and `72.40 ms` on prompts 2 and 3.
- **Conciseness beats raw tok/s:** `qwen3:1.7b` (`thinking=none`) ran at `42.48 tok/s` vs `llama3.2:1b`'s `43.32 tok/s`, yet finished **3.0× faster wall-clock** (`1061.77 ms` vs `3217.42 ms`) because it emitted 41 tokens on average instead of 138.
- **The silent blank-answer bug:** With `thinking=on` (Ollama's default for `qwen3:1.7b`), `ttft_any_ms` looked fast (`150.28 ms`), yet all 3 streaming runs hit `finish_reason="length"` at 180 tokens inside `delta.reasoning` (827–965 chars) with **0 characters of visible answer**.

### 2. Strict Pydantic Structured Outputs (`InfraDiagnostic`, 3 Incident Cases)

| Model | Pass Rate | Attempt-1 Rate | Avg Attempts | Service Accuracy | Ports Accuracy | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma3:270m` | 0% (0/3) | 0% (0/3) | 3.0 | 0% | 0% | N/A |
| `llama3.2:1b` | **100% (3/3)** | **100% (3/3)** | **1.0** | **100%** | **100%** | **2548.07** |
| `qwen3:1.7b` (`thinking=none`) | **100% (3/3)** | **100% (3/3)** | **1.0** | **100%** | **100%** | 4307.74 |

## Screenshots

Captured from real runs on Apple M1 (stored under `screenshots/step1-llm-basics/`):

- Tests & Ruff lint: [01-tests-and-lint.jpg](../screenshots/step1-llm-basics/01-tests-and-lint.jpg)
- Live 3-model benchmark (`make bench`): [02-benchmark-3-models.jpg](../screenshots/step1-llm-basics/02-benchmark-3-models.jpg)
- Strict Pydantic extraction (`llama3.2:1b`): [03-structured-output-llama32.jpg](../screenshots/step1-llm-basics/03-structured-output-llama32.jpg)
- `gemma3:270m` `[1, 2, 3, ...]` counting loop: [04-gemma3-counting-loop.jpg](../screenshots/step1-llm-basics/04-gemma3-counting-loop.jpg) / [04b-gemma3-errors-continued.jpg](../screenshots/step1-llm-basics/04b-gemma3-errors-continued.jpg)
- FastAPI SSE streaming (`make api` + `curl -N`): [05-sse-stream-start.jpg](../screenshots/step1-llm-basics/05-sse-stream-start.jpg) / [06-sse-stream-metrics-done.jpg](../screenshots/step1-llm-basics/06-sse-stream-metrics-done.jpg)

## Real Gotchas We Caught Live

1. **`extra_body={"think": False}` and `/no_think` were ignored on Ollama `/v1/chat/completions`.** Both still triggered `message.reasoning` and hit `finish_reason="length"` with empty `content`. Only **`reasoning_effort="none"`** cleanly turned thinking off (dropping a 1-word `pong` reply from 128 wasted tokens down to `3` completion tokens) and worked harmlessly on `gemma3:270m` and `llama3.2:1b`.
2. **Grammar-constrained `json_schema` guarantees syntax, not termination or truth.** All 9 `gemma3:270m` attempts entered a degenerate counting loop inside `affected_ports` (`[1, 2, 3, 4, 5, ...]`) until `max_tokens=384` truncated the JSON mid-array (`Unbalanced JSON object`).
3. **Small models copy schema descriptions and invent plausible numbers.** In a live CLI test, `llama3.2:1b` emitted `"root_cause": "Concise technical root cause summary.: Docker app container crashed with OOMKilled"`; in the Kubernetes benchmark it suggested `"initialDelaySeconds to 300 (5 minutes)"` without being asked for a number.
4. **Fluent hallucination proves why Step 2 (RAG) is mandatory.** During our CLI smoke test, `qwen3:1.7b` confidently claimed Nginx `max_fails=3` and `fail_timeout=30s` block a *client IP* — they actually mark an *upstream backend server* unavailable inside an `upstream {}` block.
5. **Mid-stream retries duplicate tokens.** Retrying a failed HTTP call *before* the first emitted chunk is safe; retrying *after* tokens reached the client corrupts output. Our client emits an `event: error` with `partial_stream: true` instead.

## AWS & Production Mapping

| Local Step 1 Component | Production / AWS Equivalent | Key Operational Setting |
| --- | --- | --- |
| FastAPI SSE `/chat/stream` | ECS Fargate / EKS behind ALB or Nginx | `X-Accel-Buffering: no`, ALB idle timeout > worst-case generation time, graceful client-disconnect cancellation |
| `LLMClient` OpenAI-compat wrapper | LiteLLM proxy / Amazon Bedrock / vLLM | Explicit timeouts, `max_retries=0` inside SDK, jittered backoff on `429`/`5xx`, circuit breaker |
| `GenerationMetrics` stdout logs | CloudWatch / OpenTelemetry / Prometheus | Alert on `ttft_answer_p95` separately from `ttft_any_p95`, track `finish_reason="length"` spike rate |
| Local Ollama `:11434/v1` | vLLM / TGI on GPU nodes or managed API | Separate fast small model (`1B–3B` class) for routing/extraction vs larger model for synthesis |
| `.env` (`BASE_URL`/`API_KEY`) | AWS Secrets Manager / SSM Parameter Store | Never commit `.env`; rotate API keys with scoped IAM policies |

## Interview Q&A Cheat Sheet

- **Why track both `ttft_any` and `ttft_answer`?** Reasoning models stream thinking tokens immediately, masking long silent waits for end users. Tracking only first raw chunk hides terrible UX.
- **Why compute decode throughput as `(N - 1) / (t_last - t_first)`?** The first token is included in TTFT (prefill + first forward pass); dividing all `N` tokens by decode duration inflates short-response tok/s.
- **Why disable SDK hidden retries?** Implicit retries double-count latency, obscure real error rates, and make retry storms harder to diagnose. Explicit retry loops make backoff, jitter, status filtering, and `retries_used` metrics deterministic.
- **Does `response_format=json_schema` eliminate the need for Pydantic validation?** No. Providers vary in strictness, tiny models can truncate on `max_tokens`, and JSON Schema alone won't enforce domain rules (like TCP port bounds `1–65535` or preventing semantic hallucinations).
- **Why does Nginx break SSE streaming by default?** Nginx buffers upstream responses (`proxy_buffering on`), causing tokens to arrive in one giant burst instead of incrementally. Setting `X-Accel-Buffering: no` disables buffering per response.
