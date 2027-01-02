# Step 5 Deep-Dive Concept Notes — Productionizing AI Apps (Layman + Tech)

---

## 0. Zero-ML Mental Model (Start Here)

Every AI app eventually turns back into **normal backend engineering**. In Step 5, we didn't invent a single new AI concept — we added the **exact 4 boring production tools** every backend engineer already trusts:

- **Redis cache** = don't pay twice (or wait 4 seconds!) for the exact same question.
- **Prometheus `/metrics`** = know when latency, TTFT, cache hits, tokens, or blocked attacks spike.
- **Docker Compose + non-root Dockerfile** = runs identically on your laptop and in cloud containers.
- **GitHub Actions CI** = automatically runs all `60` unit & security tests across all 5 steps on every PR.
- **Zero-build single-file HTML UI** = one clean page served straight from FastAPI so humans can actually use it!

---

## 1. Why Redis? Cache-Aside Architecture, Exact vs. Semantic Caching, and Fail-Open

**4 reasons Redis earns its spot in production:**
1. **Speed:** turns a `4–10s` MISS (`embed + Postgres + Ollama`) into a **`~1–3 ms`** RAM HIT.
2. **Cost & rate-limit protection:** stops repeated FAQ questions from wasting local CPU/GPU or paid cloud tokens (`429` limits).
3. **Shared across replicas:** 3 FastAPI containers behind ALB/Nginx share **one** Redis cache (zero sticky sessions, survives container restarts!).
4. **TTL + fail-open safety:** `SETEX` auto-expires after `300s`; if Redis dies, `cache.py` skips caching and falls back to Postgres + Ollama instead of throwing `500`s.

```text
  Client (Browser UI / curl)
          │
          ▼
  1. Input Guard (0 ms) ──── blocked? ──► instant safe refusal (skips Redis, DB, LLM)
          │ (safe)
          ▼
  2. Redis 7 Cache-Aside (:6379)
     key = infra_ai:ask:<sha256(model + top_k + normalized_q)>  |  TTL 300s  |  fail-open
          ├── HIT (~1-3 ms) ─────────────────────────────────────┐
          └── MISS (or Redis down)                               │
                ▼                                                │
  3. Ollama nomic-embed-text -> query_vector                     │
  4. Postgres 16 (pgvector + FTS + RRF)                          │
  5. Doc Sanitizer (<doc> tags)                                  │
  6. Ollama qwen3:1.7b (SSE stream)                              │
  7. Citation & Number Checks                                    │
  8. Redis SETEX (save answer + sources + checks)                │
                │                                                │
                └────────────────────────────────────────────────┴──► SSE + /metrics + Audit Log
```

*(Bonus prod uses for Redis: distributed rate limiting, async indexing queues, and shared conversation history across replicas — Postgres remains the source of truth; Redis is the disposable fast lane.)*

- **Exact / normalized caching (what Step 5 implements):**
  - Lowercases + collapses extra spaces → SHA-256 key (`infra_ai:ask:<hash>`).
  - `"What is max_fails=3?"` and `"  what  is  max_fails=3? "` hit the **exact same Redis key**!
  - Latency drops from `~2,000–5,000 ms` → **`~1–3 ms`**, token cost drops to **`$0.00`**.
  - **TTL (`300s`):** expires stale answers automatically (and when docs re-index, you can bump a version prefix like `v2:` to invalidate cleanly).
- **Semantic caching (prod upgrade):**
  - Embeds incoming questions and serves a cached answer if cosine similarity `> 0.95` against a previous question (*"how does nginx max_fails work?"* ≈ *"what does max_fails do?"*).
  - **Tradeoff / danger:** subtle numeric differences! `"max_fails=1"` and `"max_fails=3"` look *very* close semantically — serving the cached answer for the wrong number is a silent bug! Always test semantic cache thresholds carefully (or stick to exact/normalized cache for technical config docs).
- **Fail-open design (`cache.py`):**
  - If Redis is down, `get_json()` returns `None` and `set_json()` quietly skips instead of crashing user requests.

---

## 1.5 SSE vs. WebSockets & Sticky Sessions

- **We use SSE (Server-Sent Events), NOT WebSockets** — LLM streaming is one-way (`HTTP POST` in, tokens out), so plain HTTP works cleanly with `curl -N`, auth headers, and ALBs (just set `X-Accel-Buffering: no` + idle timeout `> max_gen_s`).
- **No sticky sessions needed!** Every `POST /ask/stream` is one stateless HTTP request streaming over the same open TCP connection and closing on `event: done`. The next question can hit any other FastAPI pod because shared state lives in Postgres and Redis — never in container RAM.

---

## 2. Stateless Containers (Why We Swapped Local Disk → Postgres)

- **The trap in Step 4:** `read_doc_section` opened files from `/Users/ashdeepupadhyay/repos/backend-infra` on your MacBook.
- **Why that breaks when deployed:** Docker containers on ECS Fargate, Cloud Run, or Kubernetes don't have your laptop's folders!
- **The Step 5 fix:**
  - `search_docs` calls **live Postgres Hybrid RAG** (`embed → pgvector + FTS + RRF`).
  - `read_doc_section` reads **indexed rows from Postgres `doc_chunks`**.
  - `get_service_health` checks Docker/VPC service names (`postgres`, `redis`, `ollama`, `api`).
  - The LLM's tool schema didn't even need to change!

---

## 3. AI Observability: TTFT SLOs & Prometheus Metrics

Traditional web APIs track **RED** (Rate, Errors, Duration). AI APIs add **4 LLM-specific signals**:

1. **TTFT (`infra_ai_ttft_seconds`):** perceived responsiveness for streaming chat (good interactive target: `p95 < 1.0–1.5s` cloud, `< 0.5–1.5s` small local models).
2. **Total latency (`infra_ai_latency_seconds`):** full response time (watched separately from TTFT).
3. **Token burn (`infra_ai_tokens_total{direction, model}`):** directly drives cloud bills and capacity planning.
4. **Safety & cache health:** `cache_events_total` (hit rate!), `guardrail_blocks_total`, `indirect_injections_stripped_total`, and `tool_calls_total{tool_name, status}`.

```text
Cache Hit Rate = cache_hits / (cache_hits + cache_misses)

Example PromQL alerts:
  - High TTFT p95:   histogram_quantile(0.95, rate(infra_ai_ttft_seconds_bucket[5m])) > 2
  - Block spike:     rate(infra_ai_guardrail_blocks_total[5m]) > 1
  - Tool failure:    rate(infra_ai_tool_calls_total{status!="ok"}[5m]) > 0.2
```

---

## 4. CI/CD for AI Apps (What Belongs in GitHub Actions?)

- **Keep PR gates fast, cheap, and deterministic:**
  - Ruff lint + format check (catches sloppy code in seconds)
  - Unit tests across all 5 steps (mocked LLM/DB/Redis — **60/60 tests, zero flaky API calls!**)
  - Security regression tests (path traversal, symlink escape, SSRF enum, `shell_exec` block, indirect injection stripping, citation verification)
- **What NOT to put as a blocking PR check on every commit:**
  - Slow or non-deterministic live cloud LLM calls that burn money or flake randomly. Run live model evals on a **nightly schedule** or **before changing models/prompts**!

---

## 5. Common Mistakes

1. **Forgetting `X-Accel-Buffering: no`** on SSE streaming responses behind Nginx/ALBs.
2. **Running containers as `root`** (we run as `appuser` inside `python:3.11-slim`).
3. **Letting a Redis outage take down `/ask`** (always fail-open for caches!).
4. **Aggressive semantic caching on technical/numeric questions** (`max_fails=1` vs `max_fails=3`).
5. **Hardcoding secrets or committing `.env` / `logs/*.jsonl`** into Git.
6. **Putting live paid LLM calls inside PR CI** instead of deterministic unit + security tests.

---

## 6. Interview Questions to Practice

1. **Exact vs. semantic caching for a DevOps docs bot — which would you pick first and why?**
2. **Why should Redis fail-open instead of fail-closed in a RAG API?**
3. **Which 4 Prometheus metrics would you put on day-one Grafana dashboards for an LLM service?**
4. **How do you make an AI agent container stateless for Kubernetes/ECS?**
5. **How do you CI-test an LLM app without paying for API calls or flaking on every PR?**
