PYTHON ?= ../.venv/bin/python
PYTHONPATH := src
export PYTHONPATH

.PHONY: help test lint eval compare

help:
	@echo "Step 3 targets:"
	@echo "  make test     Run offline unit tests (citations, guardrails, faithfulness, logger)"
	@echo "  make lint     Run ruff check + format check"
	@echo "  make eval     Run 14-case guardrail + groundedness eval (defaults: qwen3:1.7b)"
	@echo "  make compare  Compare llama3.2:1b vs qwen3:1.7b (plus cloud via BASE_URL/API_KEY/MODEL)"

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

MODELS ?= qwen3:1.7b
COMPARE_MODELS ?= llama3.2:1b,qwen3:1.7b

eval:
	$(PYTHON) -m step3_guardrails.eval_runner --models $(MODELS) --output results/eval_latest.json

compare:
	$(PYTHON) -m step3_guardrails.eval_runner --models $(COMPARE_MODELS) --output results/eval_latest.json
