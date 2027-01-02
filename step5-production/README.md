# Step 5 — Productionize (`step5-production`)

Brings **Steps 1 + 2 + 3 + 4** together into **one unified, observable, containerized service**:

- **Unified FastAPI server** ([app.py](src/step5_prod/app.py)) with SSE streaming (`/ask/stream`), Hybrid RAG search (`/search`), safe Postgres-backed read-only agent (`/agent`), `/health`, and Prometheus `/metrics`.
- **Zero-build single-file Chat UI** ([static/index.html](src/step5_prod/static/index.html)) served at `/` — **zero React/Node/npm bloat**, showing live SSE streaming, mode toggles, clickable `[file:start-end]` citation pills, expandable source snippets, and cache/guardrail/TTFT badges.
- **Redis response cache** ([cache.py](src/step5_prod/cache.py)) with normalized keys, TTL (`300s`), and **fail-open** degradation (never crashes if Redis is down).
- **Prometheus metrics** ([metrics.py](src/step5_prod/metrics.py)) tracking TTFT, end-to-end latency, tokens, cache hit/miss, guardrail blocks, indirect injections stripped, and tool-call outcomes.
- **Docker Compose + Dockerfile** ([docker-compose.yml](docker-compose.yml), [Dockerfile](Dockerfile)) — lean non-root Python image, Postgres `pgvector:pg16`, Redis `7-alpine`, Prometheus `v3.2.1`.
- **GitHub Actions CI** ([.github/workflows/ci.yml](../.github/workflows/ci.yml)) — runs Ruff + `pytest` across **all 5 steps** (`60` tests total, zero DB/Ollama needed) on every PR & push to `main`.

- Deep-dive concept notes (layman + tech): [notes.md](notes.md)
- Publishable Medium series finale: [ARTICLE.md](ARTICLE.md)

## Backend Engineer's Quick Mental Model

This is now a normal, stateless backend microservice stack — every piece from Steps 1–4 plays one clear role:

```mermaid
flowchart LR
    UI["Browser Chat UI (/)<br/>or curl / Swagger /docs"] --> API["FastAPI (step5_prod.app)<br/>non-root container :8080"]
    API --> G["Input Guard + Sanitizer<br/>(Step 3)"]
    API <--> R[("Redis 7<br/>fail-open cache")]
    API --> PG[("Postgres 16<br/>pgvector + GIN FTS")]
    API --> O["Ollama / Cloud API<br/>(Step 1 SSE + tools)"]
    API --> A["JSONL Audit Log<br/>(secret-free)"]
    P["Prometheus :9090"] -->|"scrapes /metrics (5s)"| API
```

### Exact Unified Request Flow (`POST /ask/stream` — Redis Cache-Aside)

```text
Client
  │
  ▼
1. Input Guard (Step 3, 0 ms) ── blocked? ──► instant safe refusal (skips Redis, DB, LLM)
  │ (safe)
  ▼
2. Redis 7 Cache-Aside (:6379) — key = infra_ai:ask:<sha256(model|top_k|normalized_q)>, TTL 300s
  ├── HIT (~1-3 ms) ──────────────────────────────────────────────┐
  └── MISS (or Redis down — fail-open!)                           │
        ▼                                                         │
3. Postgres Hybrid RAG (Step 2: embed + pgvector + FTS + RRF)     │
4. Doc Sanitizer + <doc> tags (Step 3)                            │
5. Ollama SSE Stream (Step 1, X-Accel-Buffering: no)              │
6. Citation & Number Checks (Step 3)                              │
7. Redis SETEX (save answer + sources + checks)                   │
        │                                                         │
        └─────────────────────────────────────────────────────────┴──► SSE + /metrics + Audit Log
```

**Why Redis?** `~1–3 ms` repeat latency (vs. `4–10s`), `$0.00` token burn / rate-limit savings, shared across multiple FastAPI replicas (**zero sticky sessions needed** — SSE is one stateless HTTP request), and fail-open if Redis goes down.

And on **`POST /agent`** (Step 4 wired to Step 2!), `search_docs` calls **live Postgres Hybrid RAG**, and `read_doc_section` reads **indexed rows from Postgres** — **zero laptop folder needed inside Docker/K8s/ECS!**

## Setup & Commands

```bash
# Install the 2 tiny extra deps (redis, prometheus-client) into root .venv
uv pip install --python .venv/bin/python -r step5-production/requirements-dev.txt

cd step5-production
make test    # 5 offline unit tests (60/60 across all 5 steps!)
make lint    # ruff check + format check
make up      # start api + postgres + redis + prometheus (requires Docker Desktop running)
make index   # populate Postgres doc_chunks from backend-infra
make api     # or run FastAPI + Chat UI locally on http://127.0.0.1:8080 (no Docker needed for UI/agent health)
```

### URLs Once Running (`make up`)
- **Chat UI:** `http://127.0.0.1:8080/`
- **Swagger UI:** `http://127.0.0.1:8080/docs`
- **Health check (Postgres + Redis + Ollama):** `http://127.0.0.1:8080/health`
- **Prometheus raw metrics:** `http://127.0.0.1:8080/metrics`
- **Prometheus UI:** `http://127.0.0.1:9090/`

## Endpoints & Prometheus Metrics

| Endpoint | Purpose | Audience |
| --- | --- | --- |
| `GET /` | Single-file Chat UI (RAG Stream / Search / Safe Agent) | Customer-facing |
| `POST /ask/stream` | Guarded Hybrid RAG with Redis cache + live SSE streaming | Customer-facing |
| `POST /search` | Fast Hybrid RAG docs search (~60 ms, no LLM wait) | Customer-facing / Debug |
| `POST /agent` | Safe read-only tool-calling agent (Postgres-backed tools) | Customer-facing (opt-in) |
| `GET /health` | Reachability check for Postgres, Redis, and Ollama | Internal / Ops |
| `GET /metrics` | Prometheus counters & histograms (`TTFT`, latency, tokens, cache, guards, tools) | Internal / Ops |

Key metrics exposed at `/metrics`:
- `infra_ai_requests_total{endpoint, status}`
- `infra_ai_ttft_seconds{model}` (histogram)
- `infra_ai_latency_seconds{endpoint, model}` (histogram)
- `infra_ai_tokens_total{direction, model}` (`input` / `output`)
- `infra_ai_cache_events_total{endpoint, result}` (`hit` / `miss`)
- `infra_ai_guardrail_blocks_total{reason}`
- `infra_ai_indirect_injections_stripped_total`
- `infra_ai_tool_calls_total{tool_name, status}` (`ok` / `blocked` / `invalid_args` / `timeout` / `error`)

## Verification Completed

- **`make test` & `make lint` across ALL 5 steps** (exact match to `.github/workflows/ci.yml`): **`60/60` tests passed**, Ruff check & format green (`62` Python files).
- **Full 4-container Docker Compose stack verified live (`make up && make index`):**
  - `infra-ai-pg` (`pgvector/pgvector:pg16`), `infra-ai-redis` (`redis:7-alpine`), `infra-ai-api` (non-root Python 3.11), and `infra-ai-prom` (`prom/prometheus:v3.2.1`) — all **Healthy** on first boot.
  - `make index`: **`29` files → `300` chunks** embedded & stored in **`22,900.17 ms`**.
  - Chat UI (`http://127.0.0.1:8080/`): live `pg:up redis:up ollama:up`, streaming answer for `max_fails=3` / `fail_timeout=5s` (`TTFT 6306.88ms`, `TOTAL 10846.68ms`), clickable citation pills, and expandable source snippets.
  - Swagger UI (`http://127.0.0.1:8080/docs`): `/health`, `/search`, `/ask/stream`, `/agent`.

## Screenshots

Captured from live runs on Apple M1 (stored under `screenshots/step5-production/`):

- Docker Compose build/healthy (all 4 containers) + `make index` (`300` chunks, `22.9s`): [01-compose-up-and-index.jpg](../screenshots/step5-production/01-compose-up-and-index.jpg)
- Live Chat UI (`pg:up redis:up ollama:up`, citations, `TTFT`/`TOTAL`): [02-chat-ui-rag-stream.jpg](../screenshots/step5-production/02-chat-ui-rag-stream.jpg)
- Swagger UI (`/health`, `/search`, `/ask/stream`, `/agent`): [03-swagger-ui-docs.png](../screenshots/step5-production/03-swagger-ui-docs.png)

## AWS & Production Mapping

| Local Step 5 Component | Production / AWS Equivalent |
| --- | --- |
| FastAPI container (non-root) | **ECS Fargate / EKS** behind ALB (`idle_timeout > max_gen_s`, `X-Accel-Buffering: no`) |
| `pgvector/pgvector:pg16` | **Amazon RDS / Aurora PostgreSQL (`pgvector`)** |
| `redis:7-alpine` | **Amazon ElastiCache (Redis)** — fail-open so cache outage never breaks Q&A |
| `prom/prometheus:v3.2.1` | **Amazon Managed Service for Prometheus (AMP) + AMG** |
| `.github/workflows/ci.yml` | PR merge gate (unit tests + lint + deterministic guardrail/eval suites) |
| `.env` env vars | **AWS Secrets Manager / SSM Parameter Store** |

## Interview Q&A Cheat Sheet

- **Why make Redis fail-open instead of failing the request?** Caching is a latency/cost optimization, not the source of truth — if Redis drops, falling back to Postgres + LLM keeps the app available.
- **Why did Step 5 change `read_doc_section` to read from Postgres instead of local disk?** Containers in Docker/ECS/K8s are stateless and don't have your laptop's repo folder.
- **Why separate `TTFT` from total latency in Prometheus?** A streaming answer with `p95 TTFT = 300 ms` feels fast even when total generation takes `4s`; a non-streaming slow call looks broken.
- **What belongs in GitHub Actions CI for an AI app?** Fast, deterministic, zero-cost checks: unit tests, lint, tool security tests (traversal/SSRF/allowlist), citation/guardrail checks — no flaky live LLM calls gating every PR.
