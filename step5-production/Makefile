PYTHON ?= ../.venv/bin/python
PYTHONPATH := src
export PYTHONPATH

.PHONY: help up down logs test lint index api ui

help:
	@echo "Step 5 targets:"
	@echo "  make up     Build & start full stack (api + postgres + redis + prometheus)"
	@echo "  make down   Stop stack (keeps Postgres volume)"
	@echo "  make logs   Tail API container logs"
	@echo "  make test   Run offline unit tests"
	@echo "  make lint   Run ruff check + format check"
	@echo "  make index  Index backend-infra docs into Postgres pgvector"
	@echo "  make api    Run unified FastAPI + Chat UI locally on http://127.0.0.1:8080"

up:
	docker compose up -d --build --wait

down:
	docker compose down

logs:
	docker compose logs -f api

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

index:
	$(PYTHON) -m step5_prod.indexer

api:
	$(PYTHON) -m uvicorn step5_prod.app:app --host 127.0.0.1 --port 8080 --reload
