# Medium Article Draft — Step 5 (Series Finale)

**Title:** From Hallucinating `max_fails=3` to a Production AI Assistant: 5 Steps, \$0 Spent, 60 Tests Green

**Alternate Title 1:** Zero-Cost AI Engineering, Part 5: Turning 4 Toy AI Labs Into One Production Service

**Alternate Title 2:** AI Engineering Is Mostly Backend Engineering (Docker, Redis, Prometheus, CI — and a 1-File UI)

**Subtitle:** Wrapping local Ollama (`qwen3:1.7b`), `pgvector` Hybrid RAG, prompt-injection guardrails, and a read-only agent into one containerized FastAPI app with SSE streaming, Redis caching, Prometheus metrics, and GitHub Actions CI.

**Suggested Tags:** `AI Engineering`, `FastAPI`, `Docker`, `Prometheus`, `DevOps`

---

> *(Editorial note: Formatted for direct Medium paste — ASCII diagrams and bullet lists only, zero Mermaid or Markdown tables.)*

---

Five steps ago, I started with a single question on a MacBook Air:

*"Can a backend engineer actually learn production AI engineering for \$0 — without frameworks hiding what breaks?"*

Look at the real bugs we caught along the way:

- **Part 1 (LLM Basics):** `qwen3:1.7b` burned all `max_tokens` in a hidden `reasoning` field and returned blank answers; `gemma3:270m` passed JSON grammar yet looped `[1, 2, 3, 4, ...]` forever; and `qwen3:1.7b` confidently hallucinated that Nginx `max_fails=3` blocks a *client IP*.
- **Part 2 (Hybrid RAG):** Indexed 29 real `backend-infra` docs (300 chunks) into **one Postgres table** (`pgvector` + FTS + RRF) — hitting **`1.000` `Hit@5` (`18/18`)**, rescuing a query where *both* vector and FTS top-5 missed, and fixing `max_fails=3`.
- **Part 3 (Evals & Guardrails):** Caught both models inventing Franken-citations (`[nginx/ARTICLE-semaphore-ui.md:...]`) from a concrete system-prompt example, caught `qwen3`'s 1-letter `argoccd` typo, blocked 3/3 direct attacks in `0.0 ms` (`0` tokens), and stripped 3/3 indirect HTML-comment attacks.
- **Part 4 (Safe Read-Only Agent):** Told `qwen3:1.7b` *"never read secrets"* — and it escalated `../../` to **`../../../../.ssh/id_ed25519`**, blocked in `1.18 ms` by `resolve().is_relative_to(DOCS_DIR)`.

Now in **Part 5**, there are zero new ML tricks. We just turn those 4 learning labs into **one boring, reliable backend system**:

```text
  Browser Chat UI (/) -- zero build, 1 HTML file!
       |
       v
  FastAPI Container (non-root appuser, :8080)
       |
       +---> [1. Input Guard]     (0 ms, skips Redis/DB/LLM if blocked)
       +---> [2. Redis 7 Cache]   (cache-aside, TTL 300s, fail-open)
       |          | HIT (~1-3 ms) --> return immediately!
       |          | MISS (or Redis down)
       +----------+
                  v
             [3. Postgres 16]     (pgvector + FTS + RRF -- stateless!)
             [4. Doc Sanitizer]   (strips hidden prompt injections)
             [5. Ollama / Cloud]  (SSE stream OR safe tool-calling agent)
             [6. Output Checks]   (citations + numeric grounding + JSONL log)
             [7. Redis SETEX]     (caches answer for future repeats)
       |
  Prometheus (:9090) <--- scrapes /metrics every 5s
```

- **Why Redis?** Turns `4–10s` repeats into `~1–3 ms`, saves tokens/rate-limits, shares cache across multiple FastAPI replicas (no sticky sessions — SSE is one stateless HTTP request!), and **fails open** if Redis drops. Postgres stays the source of truth; Redis is the disposable fast lane.

---

## 4 Boring Production Decisions That Matter Most

- **Stateless containers beat laptop folders:** In Part 4's lab, `search_docs` scanned local `.md` files on disk. Inside Docker/ECS/Kubernetes, that folder doesn't exist — so Step 5 keeps the **exact same tool names** and swaps `search_docs` to **live Postgres Hybrid RAG** and `read_doc_section` to **indexed Postgres rows**.
- **Redis must fail open:** Exact/normalized caching turns repeated questions into `~1–3 ms` responses at `$0.00` token cost. If Redis dies, `cache.py` silently returns `None` instead of breaking `/ask`. *(Careful with semantic caching on DevOps docs — `max_fails=1` and `max_fails=3` look dangerously close to an embedding model!)*
- **Track AI metrics right beside HTTP metrics:** Prometheus exposes `infra_ai_ttft_seconds`, `infra_ai_latency_seconds`, `infra_ai_tokens_total`, `infra_ai_cache_events_total`, `infra_ai_guardrail_blocks_total`, `infra_ai_indirect_injections_stripped_total`, and `infra_ai_tool_calls_total`.
- **Keep PR CI fast and deterministic:** GitHub Actions (`.github/workflows/ci.yml`) runs Ruff lint + format + **`60/60` offline unit & security tests across all 5 steps** — zero paid API calls, zero flaky tests, zero Docker required inside CI.

---

## Why a Zero-Build Single-File UI?

No React, no Vite, no `node_modules`! One clean `static/index.html` served right from FastAPI gives you:

- Live SSE streaming (`token` by `token`)
- One-click mode toggle: **RAG Stream (`/ask/stream`)** / **Search Docs (`/search`)** / **Safe Agent (`/agent`)**
- Clickable `[file:start-end]` citation pills + expandable *"View source snippets"* drawer
- Live badges for **`CACHE HIT`**, **`BLOCKED`**, **`STRIPPED`**, **`TTFT`**, **`TOTAL`**, and **`tool_trace`**

![Live Chat UI showing streaming answer, citations, and service status](../screenshots/step5-production/02-chat-ui-rag-stream.jpg)
![Swagger UI exposing health, search, ask/stream, and agent](../screenshots/step5-production/03-swagger-ui-docs.png)
*(Upload `screenshots/step5-production/02-chat-ui-rag-stream.jpg` and `03-swagger-ui-docs.png` — optionally scroll down in the UI to grab the green `CACHE HIT` badge too!)*

![Docker Compose all 4 containers healthy and make index 300 chunks](../screenshots/step5-production/01-compose-up-and-index.jpg)
*(Upload `screenshots/step5-production/01-compose-up-and-index.jpg` — optionally add the green GitHub Actions CI check on PR #5!)*

> **[SCREENSHOT PLACEHOLDER 3]:** Prometheus UI at `http://127.0.0.1:9090/` (or raw `/metrics`) showing `infra_ai_requests_total`, `infra_ai_cache_events_total`, `infra_ai_guardrail_blocks_total`, and `infra_ai_tool_calls_total`.

---

## Final Takeaway for Backend Engineers

After building all 5 steps from scratch — **zero frameworks, \$0 cloud spend, 60 automated tests**:

- **80% of production AI engineering is backend engineering:** timeouts, retries, SSE headers, SQL indexes, caching, least-privilege tool schemas, path validation, metrics, Docker, and CI.
- **Models are untrusted dependencies:** treat every reply like user input — validate syntax, verify citations, isolate retrieved data, and never hand a prompt a `bash` tool.
- **Measure before tuning:** small deterministic evals caught every real bug in this series (`thinking=on` blank answers, `gemma3` counting loop, `ts_rank_cd` vs BM25, `nginx/ARTICLE-semaphore-ui.md`, `argoccd`, `../../../../.ssh/id_ed25519`).

All 5 steps, raw benchmark JSONs, study notes, and Docker Compose files live in the repo. If you want to compare local Ollama against Gemini, Groq, or OpenRouter next — just swap `BASE_URL`, `API_KEY`, and `MODEL` and re-run the exact same evals.

---

## Extra Standalone Medium Article Ideas From Step 5

- **"Why Semantic Caching Can Silently Break Technical Docs Bots (`max_fails=1` vs `max_fails=3`)"** — crisp comparison of exact/normalized vs. semantic caching with real DevOps examples.
- **"The 4 Prometheus Metrics Every LLM Service Needs on Day One"** — practical Grafana/PromQL alert guide (`TTFT p95`, token burn, cache hit rate, guardrail/tool failures).
- **"How to CI-Test an AI App for \$0 (Without Flaky Live LLM Calls on Every PR)"** — separating deterministic PR gates from nightly live model evals.
