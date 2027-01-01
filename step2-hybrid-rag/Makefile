PYTHON ?= ../.venv/bin/python
PYTHONPATH := src
export PYTHONPATH

.PHONY: help up down logs test lint index search ask eval api

help:
	@echo "Step 2 targets:"
	@echo "  make up      Start Postgres + pgvector container (port 5434)"
	@echo "  make down    Stop container (keeps volume)"
	@echo "  make test    Run offline unit tests (chunker, RRF, metrics, citations, API)"
	@echo "  make lint    Run ruff check + format check"
	@echo "  make index   Index Markdown docs from DOCS_DIR (default ../backend-infra)"
	@echo "  make search  Run hybrid search (override Q=... and MODE=hybrid|vector|fts)"
	@echo "  make ask     Retrieve grounded chunks + generate cited answer via local Ollama"
	@echo "  make eval    Run 18-question retrieval eval: vector vs fts vs hybrid RRF"
	@echo "  make api     Start FastAPI server on http://127.0.0.1:8001"

up:
	docker compose up -d --wait

down:
	docker compose down

logs:
	docker compose logs -f postgres

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

index:
	$(PYTHON) -m step2_rag.cli index

search:
	$(PYTHON) -m step2_rag.cli search "$(or $(Q),max_fails=3 fail_timeout)" --mode $(or $(MODE),hybrid)

ask:
	$(PYTHON) -m step2_rag.cli ask "$(or $(Q),Explain what Nginx max_fails=3 and fail_timeout=30s do based on my docs.)"

eval:
	$(PYTHON) -m step2_rag.eval --output results/eval_latest.json

api:
	$(PYTHON) -m uvicorn step2_rag.api:app --host 127.0.0.1 --port 8001 --reload
