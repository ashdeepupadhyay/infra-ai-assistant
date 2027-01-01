PYTHON ?= ../.venv/bin/python
PYTHONPATH := src
export PYTHONPATH

.PHONY: help test lint run suite

help:
	@echo "Step 4 targets:"
	@echo "  make test   Run offline unit & security tests (traversal, SSRF, allowlist, timeouts, max_steps)"
	@echo "  make lint   Run ruff check + format check"
	@echo "  make run    Run the safe agent on a question (override Q=... MODEL=...)"
	@echo "  make suite  Run live multi-step + adversarial safety suite -> results/suite_latest.json"

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

run:
	$(PYTHON) -m step4_agent.cli run "$(or $(Q),Find what SEMAPHORE_DB_DIALECT value to use in Semaphore v2.20+ and read the exact lines.)"

suite:
	$(PYTHON) -m step4_agent.cli suite --output results/suite_latest.json
