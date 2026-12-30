PY ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: install test test-integration eval eval-retrieval eval-answers ingest run lint format

install:
	python3.11 -m venv .venv && $(PIP) install -r requirements.txt

test:
	$(PY) -m pytest -q

test-integration:
	LLM_BASE_URL=$${LLM_BASE_URL:-http://localhost:11434/v1} $(PY) -m pytest -q -m integration

# Dev-split evaluation only. The test split is run once, by hand, after the config is frozen.
eval: eval-retrieval eval-answers

eval-retrieval:
	HF_HUB_OFFLINE=1 $(PY) eval/run_retrieval_eval.py --split dev

# Needs an LLM endpoint (LLM_BASE_URL) for generation and judging; takes about 45 minutes.
eval-answers:
	HF_HUB_OFFLINE=1 $(PY) eval/run_answer_eval.py --split dev --mode llm --tag dev-latest

ingest:
	$(PY) -m app.ingest

run:
	.venv/bin/uvicorn app.main:app --port 8000

lint:
	.venv/bin/ruff check .

format:
	.venv/bin/ruff format .
