# Step 2 Deep-Dive Concept Notes — Hybrid RAG & Retrieval Evals

---

## 0. Zero-ML Mental Model (Start Here)

**RAG = Retrieval-Augmented Generation.** Think of the difference between taking an exam **closed-book** vs. **open-book**:

- **Without RAG (Step 1):** the LLM answers from fuzzy memory (and guessed Nginx `max_fails=3` wrong).
- **With RAG (Step 2):**
  - **R — Retrieval:** search Postgres for the 4–5 most relevant doc snippets.
  - **A — Augmented:** paste those snippets straight into the prompt (*augmenting* the question).
  - **G — Generation:** `qwen3:1.7b` reads only those pasted snippets and writes a cited answer.
- **Why RAG instead of retraining/fine-tuning?** Update a `.md` file → re-run `make index` in milliseconds, keep data inside Postgres, and get verifiable `file:line` citations.

### Layman ↔ Tech Translation (All of Step 2 in One Glance)

```text
INDEX TIME (offline, local disk — NO HTTP fetch):
  29 .md files ─► chunker.py ─► 300 chunks
                                  ├── (source_path, start_line, end_line)  UNIQUE key (no dupes)
                                  ├── content_hash  (SHA-256: skip unchanged rows next time)
                                  ├── embedding     (nomic-embed-text: 768 floats for meaning)
                                  └── tsv           (Postgres auto-generates for exact words)
                                         └─► stored in ONE Postgres table (doc_chunks)

QUERY TIME (online):
  Question ─► nomic-embed-text (query_vector) ─► pgvector (top 20) ─┐
           └─► build_fts_query (OR words)     ─► FTS GIN  (top 20) ─┴─► RRF ─► top 4–5 chunks
                                                                                  ├── /search: return raw chunks (~60 ms)
                                                                                  └── /ask: paste into prompt ─► qwen3:1.7b ─► answer
```

- **One table, NOT two databases:** `pgvector` (meaning) and Postgres `FTS` (exact words) are just **two columns/indexes on the same `doc_chunks` table**.
- **Do NOT confuse these 3 columns:**
  - **`(source_path, start_line, end_line)`** = row identity (upsert key).
  - **`content_hash`** = SHA-256 fingerprint of text (*only* skips unchanged rows during `make index`; useless for search because changing 1 letter creates a random hash).
  - **`embedding`** = **768 decimal numbers** created by `nomic-embed-text` (GPS coordinates for *meaning* — similar meaning = numbers close together).
- **`embedding` vs. `query_vector`:** Exact same thing! `embedding` = the 768 floats of a **saved doc chunk**; `query_vector` = the 768 floats of the **user's live question**. Both MUST come from the same model (`nomic-embed-text`).
- **Two models, two jobs (and the LLM never touches Postgres!):**
  - **`nomic-embed-text` (embedding model):** math only, never writes English. Called by Python on **both** all 300 `.md` chunks (at index time) and your question (at query time).
  - **`qwen3:1.7b` (chat LLM):** English writer only. Runs **only on `/ask`** (never on `/search` or `make eval`), reading the 4–5 chunks Python pasted into the prompt.
- **Customer-facing vs. Internal endpoints (and UI mapping):**
  - **Customer-facing:** `POST /ask` (main chat box — UI shows `answer` as the bubble, `citations` as clickable `[file:line]` pills, and `hits` in an expandable *"View source snippets"* drawer) and optionally `POST /search` (fast ~60 ms *"Search Docs"* bar with no LLM call).
  - **Internal / ops only (never exposed to end users):** `GET /health` (Docker / K8s / ALB readiness probe), rank/latency debug fields (`retrieval_ms`, `generation_ms`, `vector_rank`, `fts_rank`, `score`), plus the `make index` and `make eval` CLI jobs.
- **Quick glossary:**
  - **`pgvector`** = Postgres extension adding `vector(N)` + HNSW index (search by **meaning**).
  - **`FTS`** = built-in Postgres Full-Text Search using `tsvector` + GIN index (search by **exact words/flags/ports**).
  - **`RRF`** = Reciprocal Rank Fusion — merges two ranked lists using only **position (`1, 2, 3...`)**, not raw scores.
  - **Chunk** = one Markdown heading section (up to `1200` chars, `2`-line overlap) — *never* word-by-word!
  - **Retrieval eval** = automated quiz (`Hit@k`, `Recall@k`, `MRR`) testing search quality before blaming the LLM.

---

## 1. Chunking Strategy & Line Citations

- **Intuition:** You can't paste 29 whole Markdown files into a small local model's context window. You also shouldn't slice blindly every 500 characters — that cuts sentences, code blocks, and headings in half.
- **Our approach (`chunker.py`):**
  1. Split on Markdown headings (`#`–`####`) while tracking fenced ```` ``` ```` blocks so `# bash comments` never count as headings.
  2. Maintain a breadcrumb stack (`Nginx Lab > Upstream`) and prepend `File:` + `Section:` into `embed_text` so every chunk carries its context when embedded.
  3. Pack/split oversized sections at `max_chars=1200` with `overlap_lines=2` so boundary lines aren't orphaned.
  4. Record exact 1-indexed `start_line` and `end_line` for citations (`nginx/ARTICLE.md:194-200`).
- **Document lifecycle (how we keep Postgres in sync with your docs):**
  1. **First run (`make index`):** read all 29 `.md` files locally from disk → split into 300 chunks → create 768 numbers per chunk → save in `doc_chunks` (`22.6s`).
  2. **Re-run with no edits:** SHA-256 `content_hash` matches → skip all 300 rows (`0.15s`).
  3. **Edit or add a doc:** only the new/changed chunks get re-embedded and saved (upserted by `(source_path, start_line, end_line)`).
  4. **Delete or shorten a doc:** leftover rows that no longer exist are automatically deleted.
  5. **Swap embedding model:** old numbers can't be compared with new ones → re-embed everything with `cli index --force`.
- **Data-hygiene gotcha:** Always exclude vendor/cache directories (`.git`, `.terraform`, `node_modules`, `.venv`). Our corpus had Terraform provider `CHANGELOG.md` files hiding inside `.terraform/providers/`.

---

## 2. Embeddings & Cosine Similarity (`pgvector`)

- **What an embedding is:** An embedding model (`nomic-embed-text`, 274 MB local, `768` floats) converts text into a point in 768-dimensional space where similar concepts land near each other — even if they share *zero* exact words (e.g., *"thundering herd when cache expires"* ↔ *"cache stampede" / `proxy_cache_lock`*).
- **Cosine distance in Postgres (`<=>`):** Measures the angle between two vectors, ignoring length:
  ```text
  cosine_similarity = 1 - (embedding <=> query_vector)
  (1.0 = identical direction, 0.0 = unrelated, -1.0 = opposite)
  ```
- **HNSW vs. exact scan:** At 300 chunks, a sequential scan takes <1 ms. Creating an `hnsw (embedding vector_cosine_ops)` index prepares the schema for tens of thousands of chunks while staying millisecond-fast.
- **Critical rule (when you change the embedding model):** Think of each embedding model as drawing its own **private map** — you cannot compare GPS pins from two different maps. If you swap `nomic-embed-text` for another model (like Bedrock Titan or OpenAI embeddings), you **must re-embed every single chunk** so all rows share the new map:
  ```bash
  PYTHONPATH=src ../.venv/bin/python -m step2_rag.cli index --force
  ```
  *(If the new model outputs a different number of numbers per chunk, also change `EMBED_DIM` and `vector(N)` in `sql/init.sql` and recreate the table/index.)*
- **Subtle difference between chunks and questions:** When saving doc chunks, we send `embed_text` (`File: ...\nSection: ...\n\n<content>`) to `nomic-embed-text` so the model knows where the snippet came from. When a user asks a question, we send the **raw question text** directly (`embed_query(query)`). Both still go through the exact same `nomic-embed-text` model.

---

## 3. Full-Text Search: Postgres `tsvector('simple')` vs. BM25

- **Why `'simple'` instead of `'english'`?** English stemming mangles technical strings and drops short words. `'simple'` lowercases and preserves exact tokens (`max_fails`, `8443`, `semaphore_db_dialect`, `sqlite`, `v0.36.0`).
- **Why OR-joined `to_tsquery` instead of `plainto_tsquery`?** `plainto_tsquery` puts `AND` between every word — so a question like *"Why did max_fails=1 cause a 502?"* returns **0 rows** if the word `"why"` isn't in the doc! Our `build_fts_query()` drops English stopwords and joins remaining tokens with `|`.
- **Real limitation we observed live (`ts_rank_cd` ≠ BM25):**
  - Classic **BM25** multiplies term frequency by **IDF** (Inverse Document Frequency — rare terms like `4318` or `trivy` score way higher than common terms like `port` or `http`).
  - Built-in Postgres `ts_rank_cd(..., 32)` lacks corpus-wide IDF weighting, so on `otel_ports_4318`, common words pushed `ansible/ARTICLE-semaphore-ui.md` ahead of `tracing/README.md` (`fts` `Hit@1=0.167` on `exact`).
  - In production, either pair FTS with vectors via RRF (already lifted `exact` `Hit@1` to **`1.000`**!) or upgrade lexical search to true BM25 (`pg_search` / ParadeDB or OpenSearch).

---

## 4. Reciprocal Rank Fusion (RRF)

- **The problem:** You can't safely add `cosine_similarity` (`0.0–1.0`) to `ts_rank_cd` (`0.0–∞`). The scales differ completely.
- **The RRF trick:** Throw away the raw scores and use only **rank position** (`1, 2, 3...`):

```text
RRF_score(doc) = sum over each list i of:  1 / (k + rank_i(doc))

Default k = 60
Example: doc #A is rank 2 in vector AND rank 2 in FTS:
         score = 1/(60+2) + 1/(60+2) = 0.03226

         doc #B is rank 1 in vector ONLY (absent from FTS):
         score = 1/(60+1)            = 0.01639
         -> doc #A wins!
```

- **Proof from our real `backend-infra` eval (`ansible_safe_rollout_mixed`):**
  - Neither `vector` top-5 nor `fts` top-5 contained the right chunk.
  - Because it sat in ranks 6–20 of **both** candidate pools (`vector_candidates=20`, `fts_candidates=20`), RRF promoted it straight into top-5!

---

## 5. What Is an "Eval" & What Does `eval.py` Do?

In backend engineering, `pytest` checks that code still works after a change. An **eval** (= *evaluation*) is the **exact same idea for AI** — automated tests for search or answer quality using a fixed list of questions with known right answers.

**What `eval.py` actually does (never calls `qwen3:1.7b`!):**
1. Loads 18 fixed questions from `eval/questions.json`, each tagged with `expected_paths` and `must_contain` keywords.
2. Runs all 18 questions in 3 modes: `vector` only, `fts` only, and `hybrid` (RRF).
3. Scores every result with `Hit@1`, `Hit@3`, `Hit@5`, `Recall@5`, and `MRR`.
4. Saves the summary to `results/eval_latest.json` so you can prove — with numbers — whether a future change helped or hurt.

Measure **retrieval separately from generation**! If the right doc wasn't retrieved, blaming the LLM is pointless.

```text
Hit@k     = 1 if ANY relevant chunk is in the top k results, else 0   (averaged across questions)
Recall@k  = (# of unique expected docs found in top k) / (# of expected docs)
MRR       = average of (1 / rank_of_first_relevant_chunk)   [0 if not found in top k]
```

Quick intuition:
- **`Hit@5 = 1.000`** means 18/18 questions surfaced at least one right doc inside the top 5 passed to the LLM.
- **`MRR`** cares about *where* it landed: Rank 1 = `1.00`, Rank 2 = `0.50`, Rank 4 = `0.25`.
- **Golden rule:** Keep the eval file (`eval/questions.json`) deterministic and committed in Git so every future change (chunk size, embedding model, BM25 upgrade, reranker) gets compared apples-to-apples.

---

## 6. Choosing the Two Models in Production (Embedding vs. Writer)

Production RAG systems almost always run **two separate models** (and sometimes a 3rd tiny *reranker* model):

- **Swapping the writer (`qwen3:1.7b` → Gemini / Groq / OpenRouter):** **NO re-indexing needed!** Our `config.py` separates `BASE_URL`/`API_KEY`/`MODEL` (writer) from `EMBED_BASE_URL`/`EMBED_API_KEY`/`EMBED_MODEL`/`EMBED_DIM` (embeddings).
- **How to pick the Embedding model (runs on every chunk + every query):**
  - Optimize for **speed, cost, DB size, and search accuracy** (not chat fluency).
  - Smaller vectors (`768` vs `3072` floats) use **4× less Postgres disk & HNSW RAM** and run faster.
  - Pick based on *your own* `eval.py` (`Hit@5`, `MRR`) — because swapping it later forces a **full re-index**.
- **How to pick the Writer model (runs only once at the end on `/ask`):**
  - Optimize for **faithfulness** (doesn't invent facts), **citation/JSON following**, **latency**, **cost**, and **privacy**.
  - Common production pattern: **model routing** — keep one embedding model, send easy questions to a cheap/fast writer, and route hard ones to a bigger model.

---

## 7. Common Mistakes

1. **Indexing junk dirs** (`.terraform/`, `node_modules/`, lockfile changelogs).
2. **Skipping line numbers** — without `file:start-end`, users can't verify whether the AI made something up.
3. **Using `plainto_tsquery` with natural-language questions** — silently returns 0 rows.
4. **Judging RAG only by eyeballing 2 chat answers** — always build a small deterministic `Hit@k` / `MRR` eval set early.
5. **Assuming good retrieval guarantees a faithful answer** — in our live `ask` test, `qwen3:1.7b` got the exact right Nginx chunks yet slightly fudged `fail_timeout=5s` and skipped inline citations. That's exactly why **Step 3 (Faithfulness & Citation Evals)** exists.

---

## 8. Interview Questions to Practice

1. **How do you debug a RAG system that gives wrong answers?** (Split into two steps: *retrieval eval* — did the right chunk land in top-`k`? — vs. *generation eval* — did the LLM stay faithful to the retrieved chunk?)
2. **Why Hybrid Search (vector + lexical) over vector-only?** (Exact tokens, error codes, flags, and env vars vs. semantic paraphrases.)
3. **How do you merge scores from two different search engines?** (RRF on rank positions, `1 / (k + rank)`, avoids brittle min-max normalization.)
4. **How do you keep a RAG index fresh without paying to re-embed everything?** (SHA-256 `content_hash` per chunk, upsert changed rows, delete stale keys.)
5. **Why can Postgres `ts_rank_cd` underperform on exact IDs in natural-language queries?** (Lack of corpus-wide BM25 IDF weighting; fix with RRF, stricter term weighting, or BM25.)
