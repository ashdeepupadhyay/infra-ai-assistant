# Medium Article Draft — Step 2

**Title:** My Local LLM Hallucinated Nginx `max_fails=3` — So I Built Hybrid RAG in Postgres for \$0

**Alternate Title 1:** Vector Search Isn't Enough for DevOps Docs: Testing `pgvector` + FTS + RRF on 300 Real Chunks

**Alternate Title 2:** Zero-Cost AI Engineering, Part 2: Hybrid RAG, Exact Line Citations, and the RRF Rescue

**Subtitle:** Grounding a 1.7B local model in 29 real Docker, Nginx, Kubernetes, Terraform, and Argo CD docs using `pgvector`, Postgres full-text search, and Reciprocal Rank Fusion — with an 18-question eval proving what actually works.

**Suggested Tags:** `AI Engineering`, `RAG`, `PostgreSQL`, `pgvector`, `DevOps`

---

> *(Editorial note: Formatted for direct Medium paste — ASCII diagrams and bullet lists only, zero Mermaid or Markdown tables.)*

---

In **Part 1**, I asked a fast, clean, Pydantic-validated local model (`qwen3:1.7b`) a bread-and-butter Nginx question:

*"Explain Nginx `max_fails=3` and `fail_timeout=30s` in 3 bullet points."*

It replied smoothly at `41.48 tok/s` — and **confidently got it completely wrong**, claiming `max_fails=3` blocks a *client IP* instead of marking an *upstream backend server* unavailable.

That's the exact moment every backend engineer realizes: **a better prompt won't fix missing memory.**

So in **Part 2**, I grounded the assistant in my real `backend-infra` lab docs (29 Markdown files covering Docker, Nginx, TLS, keep-alive perf, Prometheus/Grafana, Kubernetes/HPA, OpenTelemetry/Jaeger, GitHub Actions/Trivy, Terraform, Argo CD, and Ansible/Semaphore) — using **100% free local tools**:

- **Database:** `pgvector/pgvector:pg16` in Docker (one Postgres container, zero extra vector DB to babysit)
- **Embeddings:** Ollama `nomic-embed-text` (274 MB, `768` dims, local OpenAI-compatible `/v1/embeddings`)
- **Keyword search:** Postgres built-in `tsvector('simple', ...)` + GIN index
- **Fusion:** Reciprocal Rank Fusion (RRF) in ~30 lines of plain Python
- **Generator:** `qwen3:1.7b` (still \$0, still local on Apple M1)

---

## Think of RAG Like a Backend Engineer (Layman + Tech Terms)

Without RAG, an LLM takes a **closed-book exam** from memory (and guessed `max_fails=3` wrong). **RAG (Retrieval-Augmented Generation)** turns it into an **open-book exam** — using one Postgres table and zero retraining:

- **R (Retrieval):** search Postgres for the top 4–5 relevant snippets.
- **A (Augmented):** paste those snippets straight into the prompt.
- **G (Generation):** `qwen3:1.7b` reads only those pasted snippets and writes a cited answer.

Here is the plain-English translation of every moving part (yes — **one** Postgres table `doc_chunks`, *not* two databases!):

- **Chunking (`chunker.py`, not word-by-word!):** reads all 29 `.md` files locally from disk and splits them by Markdown headings (`#`–`####`), only wrapping sections over `1200` chars with a `2`-line overlap.
- **`content_hash` vs. `embedding` (don't mix these up!):** `content_hash` is a SHA-256 fingerprint used *only* to skip unchanged chunks on re-index. `embedding` is a list of **768 decimal numbers** — like GPS coordinates for *meaning* — so similar concepts land close together even with different words.
- **`embedding` vs. `query_vector`:** exact same idea! `embedding` = 768 floats for a **saved doc chunk**; `query_vector` = 768 floats for the **user's live question**. Both use `nomic-embed-text`.
- **`pgvector`:** Postgres extension storing those 768 floats with an HNSW index (find by **meaning**).
- **FTS (Full-Text Search):** built-in Postgres `tsvector('simple')` + GIN index (find by **exact flags, ports, and env vars** like `8443` or `max_fails=3`).
- **RRF (Reciprocal Rank Fusion):** ~30 lines of Python merging the top 20 vector hits + top 20 FTS hits using only **rank position** (`1, 2, 3...`), not incompatible raw scores.
- **Two models, two jobs (and the LLM never touches Postgres!):** `nomic-embed-text` turns **both** `.md` chunks and your question into 768 floats (math only). `qwen3:1.7b` runs **only on `/ask`**, turning the top 4 pasted chunks into readable English.
- **Customer-facing vs. internal endpoints:** **Customer-facing** = `POST /ask` (main chat box: shows `answer` + clickable `citations` pills + expandable `hits` drawer) and optionally `POST /search` (fast ~60 ms docs search bar, no LLM call). **Internal / ops only** = `GET /health` (Docker/K8s readiness probe), debug/timing fields (`retrieval_ms`, `generation_ms`, `vector_rank`, `fts_rank`, `score`), and the `make index` / `make eval` CLI jobs.

```text
  INDEX TIME (offline, local disk — incremental by SHA-256 hash):
  29 Markdown docs
      -> Heading-aware chunker (keeps exact start_line / end_line)
      -> nomic-embed-text (768 floats per chunk)
      -> ONE Postgres 16 table: doc_chunks (text + content_hash + embedding + tsv)

  QUERY TIME (online, every question):
  User Question
      |
      +---> nomic-embed-text -> query_vector -> pgvector (top 20) --+
      |                                                             |--> RRF Merge (Python, k=60)
      +---> OR keywords ---------------------> Postgres FTS (top 20)+          |
                                                                               v
                                                                     Top 4-5 chunks + [file:line]
                                                                               |
                                                   +---------------------------+---------------------------+
                                                   v                                                       v
                                          /search: return chunks                               /ask: paste into prompt
                                          (~60 ms, no LLM call)                                -> qwen3:1.7b -> answer
```

![Incremental indexing and 18-question retrieval eval](../screenshots/step2-hybrid-rag/01-index-and-eval.jpg)
*(Upload `screenshots/step2-hybrid-rag/01-index-and-eval.jpg` — incremental `make index` + `make eval`.)*

---

## Two Data-Hygiene Traps & The Full Indexing Lifecycle

How docs enter Postgres, stay fresh, and handle model changes — in plain English:

- **Read locally from disk (zero scraping):** the indexer walks `/Users/ashdeepupadhyay/repos/backend-infra` directly (`rglob("*.md")`, read-only) and saves every piece into one Postgres table called `doc_chunks`.
- **Exact columns inside `doc_chunks`:** `(source_path, start_line, end_line)` acts as the unique ID so updates don't create duplicates; `heading` and `content` hold the text; `content_hash` (SHA-256) tracks whether text changed; `embedding` stores 768 floats from `nomic-embed-text` (we prepend `File:` + `Section:` via `embed_text` so chunks carry context); and Postgres auto-builds `tsv` for exact keyword matching.
- **When you ask a question:** your **raw question** (no `File:` wrapper needed) goes through the exact same `nomic-embed-text` model to create `query_vector`, and Postgres compares those 768 numbers against the saved `embedding` column.
- **Lifecycle when docs change:** unchanged doc -> skipped in milliseconds (`150.67 ms` vs `22,597.27 ms` on run #1 — **150x faster**); edited/added doc -> only changed chunks get re-embedded and upserted; deleted doc -> stale rows are automatically deleted.
- **Switching embedding models means re-indexing everything:** think of each embedding model as drawing its own private map — you can't compare GPS pins from two different maps. Swap `nomic-embed-text` for OpenAI or Bedrock, and you must re-embed all 300 chunks (`python -m step2_rag.cli index --force`, plus update `EMBED_DIM` / `vector(N)` if the vector size changes).
- **Swapping the writer model (e.g. `qwen3:1.7b` -> Gemini) does NOT need re-indexing:** in production, the **embedding model** (small, fast, cheap librarian — chosen by `Hit@5`/`MRR` and DB RAM, since `3072` floats take 4x the space of `768`) and the **writer model** (chosen by honesty, citation-following, latency, and cost) are almost always two separate models configured independently.
- **Trap #1: Hidden vendor docs inside `.terraform/`.** A naive `rglob("*.md")` swept up Terraform provider `CHANGELOG.md` files buried inside `.terraform/providers/`. Explicitly skipping `.git`, `.terraform`, `.venv`, and `node_modules` kept the corpus clean at exactly **29 real docs (300 chunks)**.
- **Trap #2: Bash `# comments` pretending to be headings.** Tracking fenced code blocks inside the chunker keeps YAML/bash comments intact inside their snippet and preserves exact 1-indexed `start_line` and `end_line` citations (like `nginx/ARTICLE.md:194-200`).

---

## The 18-Question Eval: Vector vs. FTS vs. Hybrid RRF

Think of an **eval** (= evaluation) as **`pytest` unit tests for AI quality**. Instead of eyeballing two chat answers and guessing *"feels better today"*, `eval.py` runs **18 fixed questions** from `eval/questions.json` (each labeled with its expected file and required keyword) across `vector`, `fts`, and `hybrid` — without calling `qwen3:1.7b` at all — and saves repeatable scores (`Hit@1`, `Hit@5`, `Recall@5`, `MRR`) to `results/eval_latest.json`.

The 18 questions span all `backend-infra` labs, split evenly into 3 categories:

- **6 Exact questions** (`max_fails=3`, `8443`, `SEMAPHORE_DB_DIALECT=sqlite`, `trivy-action@v0.36.0`, `limit_req_status 429`, `4318`/`16686`)
- **6 Conceptual questions** (paraphrased without the exact config key — e.g., *"thundering herd when a hot cache expires"* -> `proxy_cache_lock`, *"operator applies emergency kubectl hotfix"* -> `selfHeal`)
- **6 Mixed questions** (natural phrasing + specific directive — e.g., *"keepalive 32 alone do nothing when Python speaks HTTP/1.0"*)

Here are the real averages (`k=5`, `RRF k=60`, `nomic-embed-text`):

- **`vector` only (`pgvector` cosine):**
  - `Hit@1`: `0.778`
  - `Hit@3`: `0.944`
  - `Hit@5`: `0.944` (17/18)
  - `Recall@5`: `0.657`
  - `MRR`: `0.861`
  - Avg latency: `93.66 ms`

- **`fts` only (Postgres `'simple'` GIN + `ts_rank_cd`):**
  - `Hit@1`: `0.389`
  - `Hit@3`: `0.722`
  - `Hit@5`: `0.833` (15/18)
  - `Recall@5`: `0.602`
  - `MRR`: `0.569`
  - Avg latency: **`16.86 ms`**

- **`hybrid` (RRF merging top-20 vector + top-20 FTS):**
  - `Hit@1`: **`0.833`**
  - `Hit@3`: `0.889`
  - `Hit@5`: **`1.000` (18/18!)**
  - `Recall@5`: **`0.750` (+9.3 points over vector-only!)**
  - `MRR`: **`0.886`**
  - Avg latency: **`62.38 ms`**

And look at the **exact-token category** (`n=6`):

- `vector` alone: `Hit@1 = 0.833`, `MRR = 0.917`
- `fts` alone: `Hit@1 = 0.167`, `MRR = 0.472`
- **`hybrid` RRF: `Hit@1 = 1.000`, `Hit@5 = 1.000`, `MRR = 1.000` (6/6 at Rank #1)**

*(See `screenshots/step2-hybrid-rag/01-index-and-eval.jpg` above for the live `make eval` table and category breakdown.)*

---

## My Favorite Result: The "RRF Rescue"

One mixed question (`ansible_safe_rollout_mixed` — asking about dry runs and canary rollouts with `--check --diff`) produced a textbook demo of why **Reciprocal Rank Fusion** beats either retriever alone:

- `vector` top-5: **MISS (`rank = None`)**
- `fts` top-5: **MISS (`rank = None`)**
- **`hybrid` RRF top-5: HIT (`rank = 5`)**

How? Because the formula throws away incompatible raw scores and uses only rank positions:

```text
  RRF_score(doc) = 1 / (60 + vector_rank) + 1 / (60 + fts_rank)
```

The right doc sat quietly in ranks 6–20 of **both** candidate lists. Neither retriever alone pushed it into the top 5 — yet RRF saw it show up in *both* pools and promoted it straight into the winner's circle!

---

## Honest Surprise: Why Postgres FTS Scored Only `0.167` Hit@1 on Exact Queries

I expected Postgres FTS to crush `exact` queries solo. It didn't — it completely missed `otel_ports_4318`!

Why? Because built-in Postgres `ts_rank_cd` is **not true BM25**. It lacks corpus-wide **IDF** (Inverse Document Frequency) weighting, so common words like `"port"`, `"http"`, and `"ui"` inside a dense Semaphore UI chunk outscored the rare, high-signal token `"4318"`.

Two key takeaways for production search:

- Pairing Postgres FTS with `pgvector` via RRF instantly turned `0.167` into **`1.000` `Hit@1`**.
- If you outgrow RRF + `ts_rank_cd`, swap the lexical side for true BM25 (`pg_search` / ParadeDB or OpenSearch) and re-run the exact same 18-question eval to verify the gain.

![Hybrid RRF search for SEMAPHORE_DB_DIALECT=sqlite](../screenshots/step2-hybrid-rag/02-hybrid-search-semaphore.jpg)
*(Upload `screenshots/step2-hybrid-rag/02-hybrid-search-semaphore.jpg`.)*

---

## Full Circle: Re-Asking `max_fails=3` With RAG

Remember Part 1's hallucination? I re-ran the exact same question through `make ask`:

- **Part 1 (no RAG):** claimed `max_fails=3` blocks a **client IP**.
- **Part 2 (Hybrid RAG):** retrieved `nginx/notes.md:35-44` and `nginx/ARTICLE.md:194-200`, and correctly explained that Nginx removes an unhealthy **upstream backend** from the pool (`retrieval=231.4ms`).

**And notice the subtle bug that sets up Part 3:** Even with the right docs in the prompt, `qwen3:1.7b` gave a slightly fuzzy description of `fail_timeout=5s` (it acts as both the counting window *and* the bench duration) and skipped inline `[file:line]` tags.

**Good retrieval is half the battle — automated faithfulness & citation checks are the other half.**

![Grounded ask response with file:line citations](../screenshots/step2-hybrid-rag/03-ask-max-fails-citations.jpg)
*(Upload `screenshots/step2-hybrid-rag/03-ask-max-fails-citations.jpg` — optionally add a Swagger UI screenshot from `http://127.0.0.1:8001/docs` after running `make api`.)*

---

## What's Next (Part 3)

In **Step 3 (`step3-evals-guardrails/`)**, we build automated **faithfulness / groundedness and citation checks**, refusal tests for out-of-scope questions, prompt-injection defense tests, cost/latency logging, and a side-by-side comparison of local Ollama vs. a free cloud model (Gemini / Groq).

---

## Extra Standalone Medium Article Ideas from Step 2

- **"Why Postgres `ts_rank_cd` Isn't BM25 (and How RRF Fixed My Exact-Token Search)"** — focused deep dive on `simple` vs `english` stemming, `plainto_tsquery` vs OR-joined `to_tsquery`, IDF weighting, and when to add ParadeDB/OpenSearch.
- **"The `.terraform/` Trap: 3 Boring Data-Hygiene Bugs That Quietly Ruin RAG"** — vendor changelogs, bash `# comments` parsed as Markdown headings, and stale chunks without SHA-256 incremental deletion.
- **"Stop Eyeballing RAG: Build a 20-Question `Hit@k` & `MRR` Eval in 100 Lines of Python"** — beginner-friendly guide to measuring retrieval before blaming your LLM.
