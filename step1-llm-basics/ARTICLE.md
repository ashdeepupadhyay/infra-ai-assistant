# Medium Article Draft — Step 1

**Title:** I Benchmarked 3 Tiny Local LLMs on a MacBook Air — Here’s What Broke Before RAG

**Alternate Title 1:** Stop Trusting "JSON Mode": 4 Real Bugs I Caught Building an LLM Client on Apple M1

**Alternate Title 2:** Zero-Cost AI Engineering, Part 1: Streaming, TTFT, Thinking Tokens, and Why Tiny Models Loop

**Subtitle:** Building a production-minded OpenAI-compatible LLM client with 100% free Ollama models (`gemma3:270m`, `llama3.2:1b`, `qwen3:1.7b`) — and the surprising failures real benchmarks exposed.

**Suggested Tags:** `AI Engineering`, `LLM`, `Ollama`, `Python`, `DevOps`

---

> *(Editorial note: Formatted for direct Medium paste — ASCII diagrams and bullet lists only, zero Mermaid or Markdown tables.)*

---

Everyone's first AI tutorial looks the same: copy five lines of SDK code, hit a paid cloud API, print `response.choices[0].message.content`, and call it a day.

I wanted something closer to how real infrastructure systems work. So I started building an **Infra Docs AI Assistant** — grounded in my own Docker, Nginx, Kubernetes, Prometheus, Terraform, and CI/CD labs — with one strict constraint:

**100% free local inference on a MacBook Air (Apple M1, 16 GB RAM)**, using an OpenAI-compatible client that can swap to free cloud APIs (Gemini, Groq, OpenRouter) with three env vars (`BASE_URL`, `API_KEY`, `MODEL`).

Before touching vector databases, RAG, or agents, I built **Step 1**: a clean LLM client with SSE streaming, TTFT timing, explicit retries, strict Pydantic structured outputs, and a live benchmark across three local Ollama models already on my laptop:

- `gemma3:270m` (268.1M params, `Q8_0`, 278.0 MB)
- `llama3.2:1b` (1.2B params, `Q8_0`, 1259.9 MB)
- `qwen3:1.7b` (2.0B params, `Q4_K_M`, 1296.3 MB)

I expected small speed differences. Instead, I caught **four real production bugs** in under ten minutes.

---

## The Architecture (Keep It Boring, Make It Observable)

Before adding frameworks, I wanted a thin, inspectable core:

```text
  CLI / curl / Client
          |
          v
  +-----------------------+
  |   FastAPI SSE API     |  <-- X-Accel-Buffering: no
  |  /health              |
  |  /chat/stream         |
  |  /chat/structured     |
  +-----------------------+
          |
          v
  +-----------------------+
  |      LLMClient        |  <-- max_retries=0 in SDK
  |  explicit backoff     |      retries only 408/429/5xx
  |  TTFT_any & TTFT_ans  |
  +-----------------------+
      |               |
      v               v
  [Thinking FSM]  [Strict Pydantic]
  reasoning field  json_schema ->
  + <think> tags   repair retry loop
      \               /
       v             v
  +-----------------------+
  | OpenAI-Compat Server  |  <-- Ollama :11434/v1
  | (env-swappable URL)   |      or Gemini / Groq / OR
  +-----------------------+
```

In one line, the entire request/response path is:

```text
  You -> FastAPI/CLI -> LLMClient -> Ollama -> back to LLMClient -> Thinking Parser (always) -> Pydantic (only on /chat/structured) -> You
```

- Ollama never calls our parser or validator — `LLMClient` makes **one HTTP call**, receives the reply, and runs both checks locally in Python.
- The **endpoint** decides the shape (`/chat/stream` skips Pydantic for free text; `/chat/structured` always runs Pydantic and retries up to 2x on validation error).
- The **flags** decide the scratchpad (`thinking_mode` controls whether Ollama writes it; `include_reasoning` controls whether `/chat/stream` sends it).

![Unit tests and ruff lint passing](../screenshots/step1-llm-basics/01-tests-and-lint.jpg)
*(Upload `screenshots/step1-llm-basics/01-tests-and-lint.jpg` — `make test && make lint`: 19 passed, Ruff clean.)*

---

## Bug #1: The Reasoning Model That Returned Blank Answers

My very first smoke test asked `qwen3:1.7b` a trivial question:

`"Reply with one word: pong"` with `max_tokens=128`.

The response came back with `content: ""` and `finish_reason: "length"`.

It didn't crash. It didn't return a 500. It silently burned **all 128 tokens** on an **internal scratchpad** — plain-English rough thinking the model writes to itself before answering, like scrap paper for math. Here is the exact real output from `qwen3:1.7b`:

```text
  {
    "content": "",
    "reasoning": "Okay, the user wants me to reply with one word: \"pong\".
      Let me think. First, the command is to reply with one word. So I need
      to make sure it's just one word. Wait, \"pong\" is a term from the game
      Pong, but the user might be testing if I know the game..."
  }
```

Both `reasoning` and `content` share the exact same `max_tokens` budget — so it ran out of tokens overthinking `"pong"` and left the user-visible answer blank.

To make this easy to control without hiding it, my API exposes two separate switches:

- **`thinking_mode` (`"none"` | `"on"` | `"auto"`):** tells the model whether to **generate** that scratchpad (`"none"` by default for fast, clean answers).
- **`include_reasoning` (`false` | `true`):** tells `/chat/stream` whether to **send** that scratchpad as separate `event: reasoning` chunks (handy if a UI wants a collapsible "Thought process…" panel).

Things got even weirder when I tried to turn thinking off on Ollama's OpenAI-compatible `/v1/chat/completions` endpoint:

- Passing `"think": false` -> **ignored.** Still burned 64 tokens reasoning, returned `content: ""`.
- Prefixing the prompt with `"/no_think"` -> **ignored.** Still burned 64 tokens reasoning, returned `content: ""`.
- Passing `"reasoning_effort": "none"` -> **worked.** Returned `"Pong"` in just **3 completion tokens** (`finish_reason: "stop"`), and was accepted cleanly by both `gemma3:270m` and `llama3.2:1b`.

In streaming mode, this creates an even sneakier dashboard lie. Look at the numbers from my live benchmark of `qwen3:1.7b` with `thinking=on` (`max_tokens=180`):

- Average `ttft_any_ms` (first raw chunk): **150.28 ms** (looks blazing fast!)
- Average `ttft_ms` (first *visible answer* token): **`null`**
- Average `reasoning_chars`: **873.33 chars**
- Empty answers returned to the user: **3 out of 3**

**Senior lesson:** Always measure `ttft_any` AND `ttft_answer` separately, and alert whenever `finish_reason="length"` spikes. A green TTFT chart can hide a completely blank user experience.

Also: some servers emit reasoning as a separate field (`reasoning` / `reasoning_content`), while others emit inline `<think>...</think>` tags inside `content`. I wrote a tiny suffix-buffering streaming state machine so partial tags like `<th` + `ink>` split across SSE chunks never leak to the user.

---

## Bug #2: Speed Isn't Just Tokens Per Second

Here are the real streaming averages on my Apple M1 (16 GB RAM), measured across 3 infra prompts (Nginx keepalive, Kubernetes HPA, Docker exit code 137) after 1 warmup call per model:

- **`gemma3:270m` (`thinking=none`)**
  - Warmup: `2824.19 ms`
  - Avg TTFT (answer): `101.68 ms` (prompt 1 was `202.83 ms`, then KV cache kicked in -> `29.81 ms` and `72.40 ms`!)
  - Avg decode speed: **`109.34 tok/s`**
  - Avg output tokens: `95.33`
  - Avg total time: **`961.08 ms`**
  - Empty answers: `0 / 3`

- **`llama3.2:1b` (`thinking=none`)**
  - Warmup: **`117.42 ms`**
  - Avg TTFT (answer): **`62.41 ms`**
  - Avg decode speed: `43.32 tok/s`
  - Avg output tokens: `137.67`
  - Avg total time: `3217.42 ms`
  - Empty answers: `0 / 3`

- **`qwen3:1.7b` (`thinking=none`)**
  - Warmup: `189.58 ms`
  - Avg TTFT (answer): `117.36 ms`
  - Avg decode speed: `42.48 tok/s`
  - Avg output tokens: **`41.00`**
  - Avg total time: `1061.77 ms`
  - Empty answers: `0 / 3`

- **`qwen3:1.7b` (`thinking=on`)**
  - Warmup: `663.42 ms`
  - Avg TTFT (any token): `150.28 ms`
  - Avg TTFT (answer): **`null`**
  - Avg decode speed: `41.11 tok/s`
  - Avg output tokens: `180.00` (all spent in `delta.reasoning`)
  - Avg total time: `4507.10 ms`
  - Empty answers: **`3 / 3`**

Look closely at `llama3.2:1b` vs `qwen3:1.7b` (`thinking=none`):

`qwen3:1.7b` generated tokens slightly **slower** (`42.48` vs `43.32 tok/s`), yet finished **3.0× faster wall-clock** (`1.06s` vs `3.22s`).

Why? Because of the fundamental latency equation:

```text
  Total Latency = TTFT + (Output Tokens - 1) / Decode tok/s
```

Decode is memory-bandwidth-bound on a laptop — that's why `278 MB` `gemma3:270m` flies at `109 tok/s` while both `~1.3 GB` models sit around `42–43 tok/s`. And **verbosity often matters more than raw hardware speed**: cutting output from 138 tokens to 41 tokens beat chasing faster silicon.

![Live 3-model Ollama benchmark output](../screenshots/step1-llm-basics/02-benchmark-3-models.jpg)
*(Upload `screenshots/step1-llm-basics/02-benchmark-3-models.jpg` — `make bench` output including `qwen3:1.7b (thinking=on)` returning `empty=True finish=length`.)*

---

## Bug #3: Constrained JSON Guarantees Syntax, Not Sanity

Next, I fed 3 realistic infrastructure incidents (Nginx 502 on port `8443`, Prometheus scrape failure on `9090`/`9100`, Kubernetes `CrashLoopBackOff` on `8080`) into a strict Pydantic schema (`InfraDiagnostic`) with `response_format={"type": "json_schema", "strict": True}` and up to 2 validation-error repair retries.

Here is how the three models scored:

- **`gemma3:270m`:** **0% pass rate (0/3)** — failed all 9 attempts!
- **`llama3.2:1b`:** **100% pass rate (3/3)** on Attempt 1 — 100% `service` & `affected_ports` accuracy — avg latency **`2548.07 ms`**
- **`qwen3:1.7b` (`thinking=none`):** **100% pass rate (3/3)** on Attempt 1 — 100% `service` & `affected_ports` accuracy — avg latency `4307.74 ms`

Why did `gemma3:270m` fail even with grammar-constrained `json_schema`? I opened `results/benchmark_latest.json` and laughed out loud:

```text
  {
    "service": "nginx",
    "severity": "low",
    "root_cause": "Nginx reverse proxy is listening on port 8443",
    "affected_ports": [
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, ...
```

The grammar constraint forced valid JSON *syntax*, so the 270M model dutifully produced valid integers — forever — until `max_tokens=384` sliced the JSON off mid-array!

Even on the models that passed 100%:

- In a CLI smoke test, `llama3.2:1b` leaked the JSON schema field description straight into its answer: `"root_cause": "Concise technical root cause summary.: Docker app container crashed with OOMKilled"`.
- In the Kubernetes incident, `llama3.2:1b` invented `"Increase initialDelaySeconds to 300 (5 minutes)"` — a confident guess pulled from thin air.

**Senior lesson:** Strict schemas + Pydantic validation (`extra="forbid"`, `strict=True`, port range `1–65535`) are table stakes — they catch formatting and type bugs like `"8443"` instead of `8443`. They do *not* stop small models from looping or guessing. Always test model size floors on your actual schema before shipping.

![Strict Pydantic structured output on llama3.2:1b](../screenshots/step1-llm-basics/03-structured-output-llama32.jpg)
![gemma3:270m infinite counting loop inside affected_ports](../screenshots/step1-llm-basics/04-gemma3-counting-loop.jpg)
*(Upload `screenshots/step1-llm-basics/03-structured-output-llama32.jpg` and `04-gemma3-counting-loop.jpg`.)*

---

## Bug #4: Fluent Hallucinations (Why We Need RAG Next)

My favorite moment of Step 1 happened during a quick streaming CLI smoke test. I asked `qwen3:1.7b`:

`"Explain Nginx max_fails=3 and fail_timeout=30s in 3 bullet points."`

It responded smoothly at `41.48 tok/s` — zero hesitation, crisp formatting — and claimed:

- `max_fails=3` limits failed requests before **blocking a client IP**.
- `fail_timeout=30s` sets a 30-second timeout between failures before **the IP is blocked**.

That is completely wrong. In Nginx `upstream {}` blocks, `max_fails` and `fail_timeout` control passive health checks on **upstream backend servers**, not client IPs.

A fast, well-structured, Pydantic-validated API is useless if it confidently teaches you the wrong Nginx directive during an outage.

---

## 3 Small Production Details Worth Copying Today

- **Disable hidden SDK retries (`max_retries=0`):** Write your own explicit retry loop with exponential backoff + jitter on transient errors only (`408`, `429`, `5xx`, timeouts). Never retry `400`/`401`/`404`, and never silently retry *mid-stream* after tokens have already been sent to the user.
- **Set `X-Accel-Buffering: no` on FastAPI SSE responses:** Otherwise Nginx reverse proxies silently buffer your entire stream and dump it in one chunk at the end.
- **Benchmark locally first, swap to cloud with env vars:** The exact same client runs free on Ollama today and hits Gemini, Groq, or OpenRouter tomorrow just by changing `BASE_URL`, `API_KEY`, and `MODEL`.

## Two Endpoints, Two Jobs (Plus Free Swagger UI)

FastAPI gives you interactive Swagger docs at `http://127.0.0.1:8000/docs` automatically (ReDoc at `/redoc`), exposing two core endpoints with very different jobs:

- **`POST /chat/stream` (for humans):** returns `text/event-stream` SSE chunks immediately (`event: token`, optional `event: reasoning`, final `event: metrics`, and `event: done`). Use `curl -N` to watch tokens live since Swagger UI buffers streams.
- **`POST /chat/structured` (for programs):** waits until the full JSON finishes, validates it strictly with Pydantic (`InfraDiagnostic`), retries with the exact validation error if anything breaks, and returns `diagnostic`, `schema_attempts`, `used_json_object_fallback`, and `metrics`.
- **`GET /health`:** checks Ollama connectivity and lists available models.

![Live FastAPI SSE streaming tokens](../screenshots/step1-llm-basics/05-sse-stream-start.jpg)
![Live FastAPI SSE metrics and done event](../screenshots/step1-llm-basics/06-sse-stream-metrics-done.jpg)
*(Upload `screenshots/step1-llm-basics/05-sse-stream-start.jpg` and `06-sse-stream-metrics-done.jpg`.)*

---

## What's Next (Part 2)

In **Step 2**, we fix Bug #4 by indexing my real Markdown docs from `backend-infra` into **Postgres (`pgvector` + full-text search) merged with Reciprocal Rank Fusion (RRF)** — so exact tokens like `max_fails=3`, `8443`, and `SEMAPHORE_DB_DIALECT=sqlite` never get buried by fuzzy embeddings. And we'll build a deterministic 15–20 question retrieval eval (`Hit@k`, `Recall@k`, `MRR`) comparing vector-only vs FTS-only vs hybrid RRF.

Code, unit tests, raw benchmark JSON, and deep-dive study notes are all in the repo (`step1-llm-basics/`).

---

## Extra Standalone Medium Article Ideas from Step 1

- **"The Hidden `ttft_any` vs `ttft_answer` Bug in Reasoning Models"** — a crisp short post focused purely on why `qwen3` / DeepSeek-style `reasoning` tokens silently break dashboards and structured JSON limits (with the `think: false` vs `reasoning_effort="none"` discovery).
- **"Why `response_format=json_schema` Still Fails: Inside a 270M Model's Infinite Counting Loop"** — deep dive into constrained decoding, grammar vs semantics, Pydantic `strict=True`, and validation-error repair loops.
- **"Reading Bandwidth Is All You Need: Why a 278MB Model Hit 110 tok/s on My MacBook Air M1"** — beginner-friendly hardware intuition connecting prefill, decode, KV prefix caching, quantization (`Q8_0` vs `Q4_K_M`), and Apple Silicon memory bandwidth.
