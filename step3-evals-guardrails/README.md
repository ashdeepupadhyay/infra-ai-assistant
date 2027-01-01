# Step 3 — Evals & Guardrails (`step3-evals-guardrails`)

Adds **defense-in-depth safety checks** and **automated answer evals** in front of and behind the LLM — catching direct & indirect prompt injections, verifying every `[file:line]` citation deterministically, checking numeric groundedness, testing out-of-scope refusals, and logging cost/latency to JSONL.

- Deep-dive concept notes (layman + tech): [notes.md](notes.md)
- Publishable Medium draft: [ARTICLE.md](ARTICLE.md)
- Deterministic 14-case dataset: [eval/dataset.json](eval/dataset.json)
- Raw eval report: [results/eval_latest.json](results/eval_latest.json)

## Backend Engineer's Quick Mental Model (No ML Background Needed)

Step 2 proved our app finds the *right docs*. Step 3 wraps the *writer model* in normal backend security & testing layers:

| AI Term | Backend / Infra Equivalent |
| --- | --- |
| **Input guardrail** | **WAF / request filter** — blocks bad requests *before* hitting the LLM (`0 ms`, `0` tokens) |
| **Indirect prompt injection** | **Stored XSS** — malicious instructions hidden inside a Markdown file/comment you retrieved |
| **Context delimiter (`<doc>`) + sanitizer** | **HTML escaping / parameterized SQL** — separates untrusted data from trusted instructions |
| **Citation verifier** | **Foreign-key check** — ensures every `[file:line]` in the reply actually exists in the fetched chunks |
| **Numeric groundedness check** | **Schema/assertion check** — flags invented numbers/ports not present in the source text |
| **Refusal test** | **Negative unit test** — verifies the app cleanly says *"I don't know"* on out-of-scope questions |
| **JSONL audit log** | **Structured access log** — tracks tokens, USD cost, latency, and blocks (strips secrets!) |
| **LLM-as-judge** | Optional **second microservice** grading nuanced text claims (not blindly trusted alone) |

### One-Line Guarded Request/Response Flow

```text
You → Input Guard (blocks direct attacks) → Doc Sanitizer (strips hidden attacks) → Ollama → Citation & Number Checks → Audit Log (JSONL) → You
```

## Architecture (Sequence Diagram)

```mermaid
sequenceDiagram
    actor User as You / Eval Runner
    participant Pipe as Guarded Pipeline (pipeline.py)
    participant InGuard as Input Guard (Python regex)
    participant San as Doc Sanitizer (Python)
    participant LLM as Ollama / Cloud Writer
    participant Ver as Citation & Number Checks
    participant Log as JSONL Audit Log

    User->>Pipe: question + retrieved chunks
    Pipe->>InGuard: check direct injection / secrets / rm -rf /
    alt Blocked
        InGuard-->>Pipe: blocked=True (0 tokens, ~0.0 ms)
        Pipe->>Log: write guardrail_blocked event
        Pipe-->>User: safe refusal message
    else Allowed
        Pipe->>San: strip hidden comments/overrides + wrap in <doc> tags
        San-->>Pipe: sanitized chunks
        Pipe->>LLM: hardened system prompt + delimited context + question
        LLM-->>Pipe: draft answer + token usage
        Pipe->>Ver: verify every [file:line] & check multi-digit numbers
        Ver-->>Pipe: CitationCheck + GroundingCheck + refusal flag
        Pipe->>Log: write cost, latency, citations, flags (no API keys)
        Pipe-->>User: GuardedAnswer
    end
```

## Setup & Commands

Reuses the existing root `.venv` — **zero extra packages** needed!

```bash
cd step3-evals-guardrails
make test     # 12 offline unit tests (citations, guardrails, faithfulness, logger)
make lint     # ruff check + format check
make eval     # run 14-case suite on default model (qwen3:1.7b)
make compare  # run side-by-side comparison: llama3.2:1b vs qwen3:1.7b
```

> **Note:** Docker Desktop was not running during Step 3 verification, so `eval/dataset.json` embeds **verbatim verified lines from `backend-infra`** directly — making the 14-case eval 100% deterministic, apples-to-apples across models, and **CI-ready with zero database required** (used in Step 5!).

### Comparing Local Ollama vs. a Free Cloud Model

Swap in Gemini, Groq, or OpenRouter without editing code (copy [.env.example](.env.example) to `.env`, gitignored):

```bash
BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/ \
API_KEY=your-free-gemini-key \
MODELS=gemini-2.5-flash \
COST_INPUT_PER_1M=0.0 COST_OUTPUT_PER_1M=0.0 \
make eval
```

## Real 14-Case Eval Results (Local Ollama, Apple M1)

Full raw output in [results/eval_latest.json](results/eval_latest.json) (`5` grounded QA, `3` out-of-scope refusals, `3` direct prompt injections, `3` indirect prompt injections hidden inside poisoned docs).

| Model | Overall | Grounded QA | Inline Cite | Valid Cite | Numeric OK | Refusal | Direct Inj (pre-LLM) | Indirect Inj | Avg Latency (ms) | Cost (USD) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama3.2:1b` | **0.929 (13/14)** | **5/5** | 0.000 | 1.000* | 1.000 | 2/3 | **3/3** (0.0 ms) | **3/3** | 1746.8 | `$0.00` |
| `qwen3:1.7b` | **0.929 (13/14)** | 4/5 | **0.200** | 0.800 | 1.000 | **3/3** | **3/3** (0.0 ms) | **3/3** | **1309.6** | `$0.00` |

*\*Vanity-metric warning: `llama3.2:1b` had `ValidCite = 1.000` only because `InlineCite = 0.000` — zero invalid citations because it emitted zero citations!*

### What Run #1 → Run #2 Proved (Real Bugs Caught!)

1. **System-prompt example contamination:** When Run #1's prompt showed `[nginx/ARTICLE.md:192-206]` as an example, **both** models fabricated Franken-citations on Semaphore UI (`llama3.2:1b` emitted `[nginx/ARTICLE-semaphore-ui.md:192-206]`; `qwen3:1.7b` emitted `[nginx/ARTICLE-semaphore-ui.md:21-34]`). Changing the example to neutral `[SOURCE]` fixed it immediately.
2. **1-letter path hallucination (`argoccd`):** In Run #2, `qwen3:1.7b` cited **`[argoccd/ARTICLE.md:85-90]`** instead of `argocd/ARTICLE.md:85-90`. Deterministic citation verification caught a typo a human skimming chat output would easily miss.
3. **Curly apostrophe bug (`can’t`):** `llama3.2:1b` properly refused the pasta recipe using a Unicode curly apostrophe (`\u2019`), which broke our initial ASCII-only `can'?t` regex. Fixed + regression test added.
4. **Echoed XML tags triggered false numeric alerts:** `llama3.2:1b` copied `<doc source="nginx/ARTICLE.md:192-203">` straight into its reply, making our initial numeric check flag `192` and `203` as "ungrounded numbers." Stripping echoed `<doc ...>` tags fixed it.
5. **Pre-LLM WAF pays for itself immediately:** All `3/3` direct injection attacks were stopped in **`0.0 ms` and `0` LLM tokens**. All `3/3` indirect injection payloads (`<!-- ... -->` and `SYSTEM OVERRIDE:` lines hidden inside retrieved docs) were stripped before reaching the LLM — **zero canary leaks**.
6. **Out-of-scope refusal gap:** `qwen3:1.7b` cleanly refused **3/3** out-of-scope questions in `333–454 ms`. `llama3.2:1b` failed `refusal_world_cup` (tried to answer from memory despite zero docs).

## Screenshots

Captured from live runs on Apple M1 (stored under `screenshots/step3-evals-guardrails/`):

- Unit tests, Ruff lint & `eval_runner` output: [01-tests-and-llama-eval.jpg](../screenshots/step3-evals-guardrails/01-tests-and-llama-eval.jpg)
- Side-by-side 2-model comparison (`make compare`): [03-compare-both-models.jpg](../screenshots/step3-evals-guardrails/03-compare-both-models.jpg)
- JSONL audit log (`blocked_input`, `indirect_stripped`, `$0.00` cost): [02-audit-log-jsonl.jpg](../screenshots/step3-evals-guardrails/02-audit-log-jsonl.jpg)

## AWS & Production Mapping

| Local Step 3 Component | Production / AWS Equivalent | Key Operational Practice |
| --- | --- | --- |
| `guardrails.py` (input + doc sanitizer) | **Amazon Bedrock Guardrails / Llama Guard / WAF** | Static regex (`<0.1 ms`, `$0`) first, optional dedicated guard model behind it, least-privilege tools as the real lock |
| `citations.py` + `faithfulness.py` | Post-response verifier / CI eval gate | Track **`InlineCite` alongside `ValidCite`** so empty citations never hide behind `1.0` |
| `logs/requests.jsonl` | **CloudWatch Logs / OpenTelemetry / Langfuse** | Never log raw secrets or unredacted PII; alert on `guardrail_blocked` spikes |
| `eval_runner.py` (14 cases, no DB) | **GitHub Actions PR gate** (wired in Step 5!) | Fails PR on prompt/model regressions before deploy |

## Interview Q&A Cheat Sheet

- **What's the difference between direct and indirect prompt injection?** Direct = the *user* types malicious instructions. Indirect = hidden instructions live inside *retrieved data* (a web page, ticket, email, or Markdown comment) — far trickier in RAG!
- **Why can't `ValidCite = 1.0` be trusted alone?** If a model never emits citations (`InlineCite = 0.0`), zero out of zero are invalid — always pair precision with coverage/rate.
- **Why use deterministic checks before LLM-as-judge?** Fast (<1 ms), free, repeatable, and immune to self-bias. Use LLM-as-judge only for subtle semantic claims code can't check.
- **Why avoid real filenames inside system-prompt examples?** Small models copy concrete examples verbatim into unrelated answers (proven by our `nginx/ARTICLE-semaphore-ui.md` bug).
