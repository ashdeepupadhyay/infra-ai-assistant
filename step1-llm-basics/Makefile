PYTHON ?= ../.venv/bin/python
PYTHONPATH := src
export PYTHONPATH

.PHONY: help test lint stream structured api bench

help:
	@echo "Step 1 targets:"
	@echo "  make test        Run unit tests (offline, mocked)"
	@echo "  make lint        Run ruff linter and format check"
	@echo "  make stream      Stream an infra question in the terminal"
	@echo "  make structured  Run strict Pydantic incident extraction"
	@echo "  make api         Start FastAPI SSE server on :8000"
	@echo "  make bench       Run live 3-model Ollama benchmark"

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

stream:
	$(PYTHON) -m step1_llm.cli stream "$(or $(Q),Explain Nginx max_fails=3 and fail_timeout=30s in 3 bullet points.)"

structured:
	$(PYTHON) -m step1_llm.cli structured "$(or $(INCIDENT),Nginx ingress on port 8443 returned 502 Bad Gateway after the Docker app container crashed with OOMKilled. Restart the container, raise memory limit, and verify health check.)"

api:
	$(PYTHON) -m uvicorn step1_llm.api:app --host 127.0.0.1 --port 8000 --reload

bench:
	$(PYTHON) -m step1_llm.benchmark --output results/benchmark_latest.json
