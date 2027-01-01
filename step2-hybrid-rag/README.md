# Step 2 — Hybrid RAG + Early Retrieval Evals (`step2-hybrid-rag`)

Indexes your real Markdown docs from `/Users/ashdeepupadhyay/repos/backend-infra` into **Postgres 16 (`pgvector` + Full-Text Search)**, merges both ranked lists with **Reciprocal Rank Fusion (RRF)**, returns exact `file:start-end` citations, and measures quality deterministically with an **18-question eval** (`Hit@k`, `Recall@k`, `MRR`).

- Deep-dive concept notes: [notes.md](notes.md)
- Publishable Medium draft: [ARTICLE.md](ARTICLE.md)
- Eval dataset: [eval/questions.json](eval/questions.json)
- Raw eval artifact: [results/eval_latest.json](results/eval_latest.json)

## Backend Engineer's Quick Mental Model (No ML Background Needed)

Think of RAG as **"search Postgres first, paste the matching rows into the prompt second"** — instead of hoping the LLM memorized your docs:

| AI / RAG Term | Backend / Infra Equivalent |
| --- | --- |
| **Chunking** | Splitting a big Markdown file into small searchable DB rows (keeping `start_line` / `end_line`) |
| **Embedding (`768` floats)** | A semantic fingerprint of a paragraph — similar meaning = numbers close together |
| **`pgvector` + HNSW index** | A specialized Postgres index to find rows with the closest numeric fingerprint |
| **Postgres FTS (`tsvector` + GIN)** | Exact keyword index for flags, ports, and env vars (`max_fails=3`, `8443`, `sqlite`) |
| **Reciprocal Rank Fusion (RRF)** | Merging two differently-scored SQL `ORDER BY` lists using only their row rank (`1, 2, 3...`) |
| **`content_hash` incremental index** | Idempotent sync (like `rsync` / ETag): skip re-embedding rows whose SHA-256 hash didn't change |
| **`Hit@k`, `Recall@k`, `MRR`** | Automated unit-test scores for search quality (did the right doc land in the top `k`?) |

### One-Line Request/Response Flow

```text
You → FastAPI/CLI → HybridRetriever → Postgres (vector + FTS) → RRF merge (Python) → [optional] Ollama (cited answer) → You
```

- **`/search`** stops right after RRF merge and returns matching doc chunks + `file:start-end` citations.
- **`/ask`** takes those top chunks, pastes them into the LLM prompt, and asks Ollama to answer *only* from them.

## Architecture (Sequence Diagram)

```mermaid
sequenceDiagram
    actor User as You (CLI / curl / Swagger)
    participant API as FastAPI or CLI
    participant Ret as HybridRetriever
    participant Emb as Ollama Embed (nomic-embed-text)
    participant PG as Postgres 16 (pgvector + GIN FTS)
    participant RRF as RRF Merger (Python fn)
    participant LLM as Ollama Chat (qwen3:1.7b)

    User->>API: query (search or ask)
    API->>Ret: search(query, mode="hybrid")
    Ret->>Emb: embed query -> 768 floats
    Emb-->>Ret: query_vector
    Ret->>PG: cosine search (top 20, HNSW)
    PG-->>Ret: vector_hits
    Ret->>PG: full-text search (top 20, GIN simple)
    PG-->>Ret: fts_hits
    Ret->>RRF: fuse(vector_ids, fts_ids, k=60)
    RRF-->>Ret: top_k hits with file:line citations
    alt /search
        Ret-->>API: SearchResponse (hits + ranks)
        API-->>User: JSON hits
    else /ask
        Ret->>LLM: system guard + top_k chunks + question
        LLM-->>Ret: grounded answer
        Ret-->>API: AskResponse (answer + citations + timings)
        API-->>User: JSON answer
    end
```

## How Docs Are Loaded, Stored, and Kept Fresh (Plain English)

- **Read locally from disk:** `make index` reads your 29 `.md` files straight from `/Users/ashdeepupadhyay/repos/backend-infra` (read-only, no HTTP fetch), skipping junk folders like `.terraform/` and `.git/`.
- **Stored in one Postgres table (`doc_chunks`, see [sql/init.sql](sql/init.sql)):**
  - `(source_path, start_line, end_line)` — unique ID for each chunk so re-runs update instead of duplicating.
  - `heading` & `content` — the readable Markdown section text (up to `1200` chars, `2`-line overlap).
  - `content_hash` — SHA-256 fingerprint used *only* to skip unchanged chunks on future runs.
  - `embedding` (`vector(768)` + HNSW index) — 768 numbers from `nomic-embed-text` representing meaning (we embed `File:` + `Section:` + content via `embed_text` for extra context).
  - `tsv` (`tsvector('simple')` + GIN index) — auto-built by Postgres for exact words, flags, and ports (`max_fails=3`, `8443`, `sqlite`).
- **Full lifecycle (when docs or models change):**
  - **Doc unchanged:** SHA-256 matches → skipped in milliseconds.
  - **Doc added or edited:** only changed/new chunks are re-embedded and upserted.
  - **Doc deleted:** stale rows are automatically removed from `doc_chunks`.
  - **Switching embedding models** (e.g., `nomic-embed-text` → OpenAI/Bedrock): old and new models place meaning on totally different "maps," so you **must re-embed every chunk**:
    ```bash
    PYTHONPATH=src ../.venv/bin/python -m step2_rag.cli index --force
    ```
    *(If the new model uses a different number of dimensions, also update `EMBED_DIM` and `vector(N)` in [sql/init.sql](sql/init.sql).)*
- **At search time:** the user's **raw question** (not wrapped in `File:`/`Section:`) goes through the exact same `nomic-embed-text` model to create `query_vector`, which Postgres compares against the saved `embedding` column.
- **Swapping the writer LLM (e.g., `qwen3:1.7b` → Gemini):** requires **zero re-indexing** because `BASE_URL`/`API_KEY`/`MODEL` are kept completely separate from `EMBED_*` in [config.py](src/step2_rag/config.py). In production, teams almost always run a small, fast embedding model + a separate writer model chosen by evals (`Hit@5`/`MRR` for embeddings, faithfulness/cost/latency for the writer).
- **What is an eval (`eval.py`)?** Automated unit tests for AI search quality: it runs the 18 fixed questions in [eval/questions.json](eval/questions.json) across `vector`, `fts`, and `hybrid` (without calling `qwen3:1.7b`), grades `Hit@k`/`Recall@k`/`MRR`, and saves [results/eval_latest.json](results/eval_latest.json) so future changes are measured instead of guessed.

## Setup & Commands

```bash
# Install Postgres driver (from repo root, reusing the Step 1 .venv)
uv pip install --python .venv/bin/python -r step2-hybrid-rag/requirements-dev.txt

cd step2-hybrid-rag
make up      # start pgvector/pgvector:pg16 on 127.0.0.1:5434 (avoids clashes on 5432/5433)
make test    # 10 offline unit tests (chunker, RRF, FTS query builder, eval metrics, API)
make lint    # ruff check + format check
make index   # chunk + embed + upsert backend-infra docs (incremental by SHA-256 hash)
make search  # run hybrid search (override Q=... MODE=hybrid|vector|fts)
make eval    # run 18-question retrieval eval -> results/eval_latest.json
make ask     # retrieve + answer with citations via local qwen3:1.7b
make api     # FastAPI server on http://127.0.0.1:8001 (Swagger UI at /docs)
```

> **Note:** Postgres is mapped to host port **`5434`** because port `5433` was already bound locally. Change `DATABASE_URL` in `.env` if needed.

### Swagger UI & Endpoints (`http://127.0.0.1:8001/docs`)

- **`GET /health`** — checks Postgres reachability and returns total indexed `chunks`, `files`, and `embed_model`.
- **`POST /search`** — returns top-`k` chunks for `mode` (`"hybrid"`, `"vector"`, `"fts"`):
  - `citation`: exact `file_path:start_line-end_line` (e.g., `nginx/ARTICLE.md:194-200`).
  - `score`: cosine similarity (`vector`), `ts_rank_cd` (`fts`), or RRF score (`hybrid`).
  - `vector_rank` / `fts_rank`: rank in each individual list (`null` if absent from that list's top 20).
- **`POST /ask`** — retrieves top-`k` chunks, asks Ollama (`reasoning_effort="none"`), returns `answer`, `citations`, `retrieval_ms`, `generation_ms`, and the exact `hits` pasted into the prompt.

## Real Indexing & Eval Results (`backend-infra` Corpus)

Indexed `/Users/ashdeepupadhyay/repos/backend-infra` using `pgvector/pgvector:pg16` + local Ollama `nomic-embed-text` (`768` dims, `RRF k=60`, `vector_candidates=20`, `fts_candidates=20`).

### Incremental Indexing Check
- **First run:** `29` Markdown files → `300` chunks embedded in **`22,597.27 ms` (~22.6s)** (skipped `.terraform/` vendor changelogs).
- **Second run (unchanged docs):** `0` chunks embedded, `300` skipped unchanged, **`150.67 ms` (150× faster)**.

### 18-Question Retrieval Eval (`vector` vs. `fts` vs. `hybrid` RRF)

Raw data in [results/eval_latest.json](results/eval_latest.json) (`6` exact, `6` conceptual, `6` mixed questions).

| Mode | Hit@1 | Hit@3 | Hit@5 | Recall@5 | MRR | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vector` (pgvector cosine) | 0.778 | **0.944** | 0.944 | 0.657 | 0.861 | 93.66 |
| `fts` (Postgres `simple` GIN) | 0.389 | 0.722 | 0.833 | 0.602 | 0.569 | **16.86** |
| **`hybrid` (RRF `k=60`)** | **0.833** | 0.889 | **1.000** | **0.750** | **0.886** | 62.38 |

Per-category breakdown:

| Category (`n=6` each) | Mode | Hit@1 | Hit@5 | MRR |
| --- | --- | ---: | ---: | ---: |
| **exact** (`max_fails=3`, `8443`, `SEMAPHORE_DB_DIALECT=sqlite`, ...) | `vector` | 0.833 | 1.000 | 0.917 |
| **exact** | `fts` | 0.167 | 0.833 | 0.472 |
| **exact** | **`hybrid`** | **1.000** | **1.000** | **1.000** |
| **conceptual** (paraphrased questions) | `vector` | 0.667 | 1.000 | **0.833** |
| **conceptual** | `fts` | 0.667 | 0.833 | 0.750 |
| **conceptual** | `hybrid` | 0.667 | **1.000** | 0.792 |
| **mixed** (exact token + natural question) | `vector` | 0.833 | 0.833 | 0.833 |
| **mixed** | `fts` | 0.333 | 0.833 | 0.483 |
| **mixed** | **`hybrid`** | **0.833** | **1.000** | **0.867** |

### Standout Real Discovery: The RRF Rescue (`ansible_safe_rollout_mixed`)
- `vector` top-5: **MISS** (`rank = None`)
- `fts` top-5: **MISS** (`rank = None`)
- **`hybrid` RRF top-5: HIT (`rank = 5`)** — because the right chunk sat between ranks 6–20 in *both* candidate lists, RRF summed both signals and promoted it into the top 5!

### Step 1 → Step 2 Redemption (`max_fails=3` & `fail_timeout=5s`)
- **Step 1 (no RAG):** `qwen3:1.7b` confidently hallucinated that `max_fails=3` blocks a **client IP**.
- **Step 2 (Hybrid RAG):** Retrieved `nginx/notes.md:35-44` and `nginx/ARTICLE.md:194-200`, and correctly explained that Nginx removes an unhealthy **upstream backend** from the pool (`retrieval=231.4ms`, `gen=14444.54ms`).
- **Why we still need Step 3:** Even with the right chunks, `qwen3:1.7b` gave a slightly imprecise explanation of `fail_timeout=5s` (it's both the counting window *and* the bench duration) and didn't emit inline `[file:start-end]` tags — setting up Step 3's faithfulness & citation checks!

## Screenshots

Captured from live runs on Apple M1 (stored under `screenshots/step2-hybrid-rag/`):

- Incremental re-index + 18-question `make eval`: [01-index-and-eval.jpg](../screenshots/step2-hybrid-rag/01-index-and-eval.jpg)
- Hybrid RRF search (`SEMAPHORE_DB_DIALECT=sqlite vs bolt`): [02-hybrid-search-semaphore.jpg](../screenshots/step2-hybrid-rag/02-hybrid-search-semaphore.jpg)
- Grounded `make ask` (`max_fails=3` with citations): [03-ask-max-fails-citations.jpg](../screenshots/step2-hybrid-rag/03-ask-max-fails-citations.jpg)

## Real Gotchas We Caught Live

1. **Vendor docs inside `.terraform/`:** `rglob("*.md")` initially matched Terraform provider `CHANGELOG.md` files under `terraform/docker/.terraform/providers/`. Filtering `EXCLUDED_DIRS` keeps the corpus clean (29 real docs instead of changelog noise).
2. **Host port `5433` already bound:** Switching Compose to `127.0.0.1:5434:5432` avoided touching the existing local service.
3. **Postgres `ts_rank_cd` ≠ BM25:** Without inverse document frequency (IDF) weighting across the whole corpus, OR-joined FTS let common words (`port`, `http`, `ui`) outrank rare exact tokens like `4318` on `otel_ports_4318` (`fts` `Hit@1=0.167` on `exact`). Pairing it with `vector` via RRF jumped `exact` `Hit@1` all the way to **`1.000`**.
4. **Plain `to_tsvector('english', ...)` mangles infra tokens:** Using `'simple'` preserves exact identifiers (`SEMAPHORE_DB_DIALECT`, `max_fails`, `v0.36.0`, `8443`).
5. **Code-block `# comments` look like Markdown headings:** Our chunker tracks fenced ```` ``` ```` blocks so bash/YAML comments never split chunks or corrupt headings.

## AWS & Production Mapping

| Local Step 2 Component | Production / AWS Equivalent | Key Operational Setting |
| --- | --- | --- |
| `pgvector/pgvector:pg16` (Docker) | **Amazon RDS / Aurora PostgreSQL (`pgvector`)** | Tune HNSW `m` / `ef_construction` and `ef_search`; monitor index RAM |
| Postgres FTS (`ts_rank_cd`) | **OpenSearch / ParadeDB `pg_search` (true BM25)** | Gives real IDF weighting for rare error codes and exact IDs |
| `nomic-embed-text` (Ollama) | **Bedrock Titan Embeddings / OpenAI `text-embedding-3-small`** | Track `embed_model` + `embed_dim` in DB; re-embed everything on model swap |
| Incremental `content_hash` sync | GitHub Action / EventBridge webhook on doc PR merge | Idempotent upsert + delete stale rows |
| `eval.py` (18 questions) | CI regression gate on chunking/prompt/model changes | Fail PR if `Hit@5` or `MRR` drops below baseline |

## Interview Q&A Cheat Sheet

- **Why use Hybrid RAG instead of vector search alone?** Embeddings capture meaning well (`conceptual`) but can blur exact identifiers, ports, error codes, and flags. Combining vector + lexical search rescues exact lookups and lifts `Recall@5`.
- **Why RRF instead of adding cosine similarity + FTS score directly?** Cosine (`0..1`) and `ts_rank_cd` (unbounded) live on incompatible scales. RRF uses only *rank position* (`1 / (k + rank)`), so no fragile score normalization is needed.
- **Why `k = 60` in RRF?** It's the standard smoothing constant from the original RRF paper — it keeps a noisy #1 spike in one list from overwhelming a chunk ranked consistently high in *both* lists.
- **Why isn't Postgres FTS quite the same as BM25?** Standard `ts_rank` / `ts_rank_cd` lacks corpus-wide IDF and BM25 length saturation, so common words can drown out rare IDs unless paired with vector search or a BM25 extension.
- **What's the difference between `Hit@5` and `MRR`?** `Hit@5` asks *"did a relevant doc show up anywhere in the top 5?"* (`0` or `1`). `MRR` rewards ranking it **higher** (`1.0` at rank 1, `0.5` at rank 2, `0.25` at rank 4).
