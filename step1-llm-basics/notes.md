# Step 1 Deep-Dive Concept Notes — LLM API Fundamentals

These notes cover the core mechanics behind calling LLMs reliably in production, anchored directly to our code in `step1-llm-basics/src/step1_llm/` and measurements from local Ollama on Apple M1 (16 GB RAM).

---

## 0. Zero-ML Mental Model (Start Here)

If you're coming from backend/infra engineering, you don't need to understand how transformers are trained to build Step 1 well. Think of an LLM endpoint as **one weird HTTP microservice**:

- You send a **list of JSON messages** (like a request payload with `system` instructions and a `user` query).
- It reads the whole input first (**prefill** — like parsing/planning a DB query).
- Then it emits the reply one small text chunk (**token**) at a time (**decode** — like streaming rows back).
- Unlike a normal REST API, the output is **probabilistic**: it can be slow, verbose, cut off mid-sentence (`finish_reason="length"`), format JSON wrong, or confidently invent facts.
- **Everything in Step 1 is ordinary backend resilience** adapted to that dependency: timeouts, retries, SSE streaming headers (`X-Accel-Buffering: no`), DTO validation (Pydantic), and latency metrics (TTFT and throughput).

### One-Line Request/Response Flow

```text
You → FastAPI/CLI → LLMClient → Ollama → back to LLMClient → Thinking Parser (always) → Pydantic (only on /chat/structured) → You
```

- **Who calls who?** Ollama never calls our parser or validator. `LLMClient` makes the single HTTP call to Ollama, gets the reply back, and runs both helpers locally in Python.
- **Endpoint decides the shape:** `/chat/stream` returns free-form text (skips Pydantic); `/chat/structured` returns strict JSON (always runs Pydantic, retrying up to 2× with the exact error if invalid).
- **Flags decide the scratchpad:** `thinking_mode` controls whether Ollama generates reasoning text; `include_reasoning` controls whether `/chat/stream` forwards it to you.

Read Sections 1–7 whenever you want the deeper "why" behind each piece.

---

## 1. Tokens, Context Windows, and KV Prefix Caching

- **Intuition:** LLMs never see raw characters or words; a tokenizer splits text into subword units (tokens). Roughly, `1 token ≈ 4 English characters` (or `~0.75 words`), though JSON punctuation, flags (`SEMAPHORE_DB_DIALECT=sqlite`), and port numbers often split into *more* tokens than prose.
- **Context Window:** Total budget shared between **prompt tokens** (system + history + docs + user query) and **completion tokens** (reasoning + visible answer). On our local models: `gemma3:270m` = 32K, `qwen3:1.7b` = 40K, `llama3.2:1b` = 128K.
- **KV Prefix Caching:** During autoregressive generation, attention keys/values for unchanged prefixes (like your system prompt and JSON schema) can be reused instead of recomputed.
  - Real evidence from our test: on `qwen3:1.7b`, a repeated ping showed `cached_tokens: 21` out of `22` prompt tokens. On `gemma3:270m`, TTFT dropped from `202.83 ms` on prompt 1 to `29.81 ms` and `72.40 ms` on prompts 2 and 3.
- **Common Mistake:** Using `len(text.split())` to budget tokens. Code, YAML, and JSON easily tokenize at 1.5–2.5× word count and blow past `max_tokens` or context limits.

---

## 2. Temperature, Sampling, and "Determinism"

- **Intuition:** At each step the model emits logits over the vocabulary. Softmax turns logits into probabilities; `temperature` scales logits before softmax:
  - `T = 0` (greedy decoding): always picks the highest-probability token. Best for extraction, classification, and unit-testable benchmarks.
  - `T = 0.2–0.5`: crisp technical answers with minor variation.
  - `T = 0.7–1.0`: creative brainstorming, higher hallucination risk.
- **Why `temperature=0` is still NOT strictly deterministic:** Floating-point non-associativity in batched GPU/Metal kernels, dynamic MoE routing, and quantization differences can flip near-tie token probabilities across runs or batch sizes.
- **Common Mistake:** Relying on `temperature=0` alone for reliability instead of pairing it with strict schemas, retries, and evals.

---

## 3. Latency Anatomy: TTFT, TPOT/ITL, Throughput, and Total Time

Every LLM request has two distinct compute phases:

1. **Prefill (compute-bound):** Processes all input tokens in parallel and produces the first output token. Dominates **TTFT** (*Time To First Token*).
2. **Decode (memory-bandwidth-bound):** Generates one token at a time autoregressively, reading model weights from memory on every step. Dominates **TPOT** (*Time Per Output Token*, a.k.a. **ITL**, inter-token latency).

### Key Formulas

```text
Total Latency      = TTFT + (N_out - 1) * TPOT

Decode tok/s       = (N_out - 1) / (t_last - t_first)
                     (subtract 1 so the first token isn't double-counted in TTFT)

End-to-End tok/s   = N_out / (t_end - t_start)
```
- **Why output length often beats hardware speed:** In our Apple M1 benchmark:
  - `qwen3:1.7b` decoded slightly *slower* than `llama3.2:1b` (`42.48` vs `43.32 tok/s`),
  - yet finished **3.0× faster end-to-end** (`1061.77 ms` vs `3217.42 ms`) simply because it emitted `41` tokens instead of `138`.
- **Bandwidth intuition for local models:** Reading a `278 MB` model (`gemma3:270m`) per token is ~4.5× less memory traffic than reading a `1.3 GB` model (`llama3.2:1b` / `qwen3:1.7b`) — matching our observed `109.34 tok/s` vs `42–43 tok/s`!

---

## 4. Server-Sent Events (SSE) Streaming

- **Why stream?** Users judge perceived latency by **TTFT**, not total time. Streaming turns a 4-second wait into a 110 ms response start.
- **Wire format:** Each event is UTF-8 text framed by `\n\n`:
  ```text
  event: token
  data: {"text": "Nginx "}

  event: metrics
  data: {"ttft_ms": 475.86, "tokens_per_sec": 38.84}

  event: done
  data: {"finish_reason": "stop"}
  ```
- **Why SSE over WebSockets for LLM APIs?** Token streaming is strictly unidirectional (server → client) over standard HTTP/1.1 or HTTP/2, plays nicely with load balancers, auth headers, and `curl`.
- **Reverse-proxy gotcha:** Nginx defaults to `proxy_buffering on`, which silently collects chunks and defeats streaming. Our FastAPI endpoint sets `X-Accel-Buffering: no` and `Cache-Control: no-cache` so proxies flush every chunk immediately.
- **Usage accounting gotcha:** Streaming responses omit `usage` unless you send `stream_options={"include_usage": True}`. Some OpenAI-compatible servers reject that option with `400`, so our client falls back to `include_usage=False` and estimates tokens (~4 chars/token) with `usage_source="estimated"`.

---

## 5. Thinking / Reasoning Tokens

Modern reasoning models (like `qwen3:1.7b`, DeepSeek-R1, o-series) emit an **internal scratchpad** — plain-English rough thinking written *before* the final answer. Across OpenAI-compatible servers, it appears in **two incompatible formats**:

1. **Structured field:** `message.reasoning` / `delta.reasoning` (Ollama `qwen3`) or `reasoning_content` (DeepSeek, vLLM, SGLang).
2. **Inline tags:** `<think>...</think>` inside `content` (raw chat templates / older servers).

Real example captured from `qwen3:1.7b` when we asked *"Reply with one word: pong"* (`max_tokens=128`):

```json
{
  "content": "",
  "reasoning": "Okay, the user wants me to reply with one word: \"pong\". Let me think.\n\nFirst, the command is to reply with one word. So I need to make sure it's just one word. The user mentioned \"pong\" as the answer, but I need to check if that's correct.\n\nWait, \"pong\" is a term from the game Pong, but the user might be testing if I know the game..."
}
```

Both fields share the same `max_tokens` budget, so the model ran out of tokens thinking and left `"content"` completely empty.

### Failure Modes We Observed Live

- **Hidden blank answers:** Asking `qwen3:1.7b` `"Reply with one word: pong"` with `max_tokens=128` burned **all 128 tokens** in `reasoning` and returned `content: ""` with `finish_reason: "length"`.
- **Misleading TTFT:** On our streaming benchmark with `thinking=on`, `ttft_any_ms` averaged `150.28 ms`, while `ttft_ms` (visible answer) was `None` on **3/3 prompts** because all 180 tokens went to `delta.reasoning` (827–965 chars).
- **Control flags differ across endpoints:** Ollama's native `/api/chat` accepts `"think": false`, but on `/v1/chat/completions` both `extra_body={"think": False}` and `"/no_think"` were **silently ignored**. Only **`reasoning_effort="none"`** disabled thinking reliably (128 tokens → 3 tokens!).
- **Chunk-boundary tag splitting:** When inline `<think>` tags stream across chunks (`"<th"` + `"ink>"`), naive string replace leaks `<th` to the user. A small suffix-buffering state machine (`ThinkingStreamParser`) prevents leaks with minimal buffering delay.

---

## 6. Structured Outputs & Strict Validation

Three escalating levels of reliability:

| Level | Mechanism | Guarantees | Weakness |
| --- | --- | --- | --- |
| 1. Prompt-only | "Return valid JSON" | None | Prose wrappers, markdown fences, missing keys |
| 2. JSON mode | `response_format={"type": "json_object"}` | Syntactically valid JSON | Arbitrary keys/types, schema drift |
| 3. Strict schema + Pydantic | `response_format={"type": "json_schema", "strict": True}` + Pydantic `strict=True` + repair retry loop | Valid grammar + runtime type/domain constraints | Cannot guarantee factual truth or prevent degenerate loops |

### Real Tradeoffs & Gotchas

- **Syntax ≠ termination or correctness:** On `gemma3:270m`, constrained decoding forced valid JSON *syntax*, yet the model looped `[1, 2, 3, 4, ...]` inside `affected_ports` until `max_tokens=384` truncated the closing `}` (0/3 pass rate).
- **Model size floor:** `1.2B` (`llama3.2:1b`) and `1.7B` (`qwen3:1.7b`) both achieved **3/3 on Attempt 1** with `100%` `service` and `affected_ports` accuracy.
- **Schema leakage:** Field `description` text is injected into the prompt; small models occasionally copy it verbatim into values (`"root_cause": "Concise technical root cause summary.: ..."`). Keep descriptions terse and unambiguous.
- **Pydantic `strict=True`:** Without it, Pydantic coerces `"8443"` (string) into `8443` (int), silently masking type bugs in model outputs.

---

## 7. Retries, Timeouts, and Error Handling

- **Explicit retries > hidden SDK retries:** Setting `max_retries=0` in the OpenAI SDK lets us control backoff, status filtering, and observability (`retries_used`).
- **Retry ONLY transient failures:** `APIConnectionError`, `APITimeoutError`, `408`, `429`, `500`, `502`, `503`, `504`. Never retry `400`, `401`, `403`, or `404`.
- **Exponential backoff + jitter:** `delay = base * 2^attempt + uniform(0, 0.25 * delay)`. Jitter prevents thundering-herd retry spikes when an upstream provider recovers.
- **Mid-stream failure rule:** If an error occurs *before* the first token is sent, retry transparently. If tokens have *already* streamed to the client, **do not retry** — emit an error event (`partial_stream: true`) so clients never receive duplicated text.
- **Timeout design:** Set a shorter `connect` timeout (e.g., `10s`) than total request timeout (`120s` locally, shorter for interactive cloud APIs) so dead hosts fail fast.

---

## 8. Common Mistakes Summary

1. Measuring only total latency (or only `ttft_any` on reasoning models).
2. Treating `finish_reason="length"` as a normal completion instead of a truncation error/warning.
3. Passing `max_tokens` too tightly for thinking models without disabling reasoning.
4. Trusting JSON mode without Pydantic domain validation (`1 <= port <= 65535`, `0.0 <= confidence <= 1.0`).
5. Leaving `proxy_buffering on` in Nginx in front of FastAPI SSE endpoints.
6. Assuming fluent technical answers are accurate (`qwen3:1.7b` confused Nginx `max_fails=3` upstream marking with client IP blocking!).

---

## 9. Interview Questions to Practice

1. **Walk me through what happens from `client.chat.completions.create(stream=True)` to a user seeing the last token.** (DNS/TLS, prefill vs decode, SSE framing, reverse-proxy buffering, `stream_options`, `finish_reason`.)
2. **A reasoning model has great TTFT on your dashboard, but users complain it feels frozen for 5 seconds. Why?** (`ttft_any` vs `ttft_answer`, hidden `reasoning` tokens.)
3. **Why did a tiny model fail structured JSON even with `json_schema` enabled?** (Constrained decoding restricts next-token masks per grammar, not semantic planning or repetition loops; `max_tokens` truncation yields invalid JSON.)
4. **How do you handle a dropped TCP connection halfway through streaming a response to a user?** (Don't silently retry and duplicate; emit typed error event, log partial state, let client offer explicit regenerate or resume.)
5. **Why is `qwen3:1.7b` slower in tok/s than `gemma3:270m` on Apple M1?** (Decode is memory-bandwidth-bound; ~1.3 GB vs ~278 MB weights read per token.)
6. **How would you cut p95 latency in half without changing hardware?** (Reduce output tokens via concise prompts/stop sequences, disable reasoning for simple tasks, leverage KV prefix caching, route simple classifications to a smaller model.)
