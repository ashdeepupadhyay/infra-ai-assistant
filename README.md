# Infra Docs AI Assistant

A hands-on, production-minded **AI Engineering** project built step-by-step on a MacBook Air (Apple M1, 16 GB RAM) using **100% free local Ollama models** by default — with `BASE_URL`, `API_KEY`, and `MODEL` env vars so any step can swap in a free cloud OpenAI-compatible API (Gemini API, Groq, OpenRouter) for side-by-side evals.

The end goal is an AI assistant grounded in real Docker, Nginx, TLS, keep-alive, Prometheus/Grafana, Kubernetes/HPA, OpenTelemetry/Jaeger, GitHub Actions/Trivy, Terraform, Argo CD, and Ansible/Semaphore labs from `backend-infra`.

## Roadmap & Progress

| Step | Topic | Status | Code & Guide | Deep-Dive Notes | Medium Article Draft |
| --- | --- | --- | --- | --- | --- |
| **Step 1** | LLM API Fundamentals (OpenAI-compat client, SSE streaming, TTFT & tok/s, retries, strict Pydantic JSON, `qwen3` thinking tokens, 3-model benchmark) | Completed | [step1-llm-basics/README.md](step1-llm-basics/README.md) | [step1-llm-basics/notes.md](step1-llm-basics/notes.md) | [step1-llm-basics/ARTICLE.md](step1-llm-basics/ARTICLE.md) |
| **Step 2** | Hybrid RAG + Early Retrieval Evals (`pgvector` + Postgres FTS + RRF + Hit@k/Recall@k/MRR) | Completed | [step2-hybrid-rag/README.md](step2-hybrid-rag/README.md) | [step2-hybrid-rag/notes.md](step2-hybrid-rag/notes.md) | [step2-hybrid-rag/ARTICLE.md](step2-hybrid-rag/ARTICLE.md) |
| **Step 3** | Evals & Guardrails (faithfulness, citations, refusals, prompt-injection tests, local vs cloud) | Completed | [step3-evals-guardrails/README.md](step3-evals-guardrails/README.md) | [step3-evals-guardrails/notes.md](step3-evals-guardrails/notes.md) | [step3-evals-guardrails/ARTICLE.md](step3-evals-guardrails/ARTICLE.md) |
| **Step 4** | Safe Read-Only Mini-Agent (allowlisted tools, Pydantic validation, path-traversal blocking, `max_steps`, audit log) | Completed | [step4-safe-agent/README.md](step4-safe-agent/README.md) | [step4-safe-agent/notes.md](step4-safe-agent/notes.md) | [step4-safe-agent/ARTICLE.md](step4-safe-agent/ARTICLE.md) |
| **Step 5** | Productionize (unified FastAPI SSE + single-file UI, Docker Compose, Redis cache, Prometheus metrics, GitHub Actions CI) | Completed | [step5-production/README.md](step5-production/README.md) | [step5-production/notes.md](step5-production/notes.md) | [step5-production/ARTICLE.md](step5-production/ARTICLE.md) |

## Quick Start (Step 1)

```bash
cd step1-llm-basics
make test
make lint
make stream
make structured
make bench
```

See [step1-llm-basics/README.md](step1-llm-basics/README.md) for full setup instructions, real Apple M1 benchmark tables, and gotchas.

## Switching Between Local Ollama and Free Cloud APIs

Copy [.env.example](.env.example) to `.env` (gitignored) and set:

```bash
BASE_URL=http://localhost:11434/v1
API_KEY=ollama
MODEL=qwen3:1.7b
```

Swap `BASE_URL` / `API_KEY` / `MODEL` to point the exact same client at Gemini's OpenAI-compatible endpoint, Groq, or OpenRouter without changing application code.
