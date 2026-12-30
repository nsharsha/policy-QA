PY ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: install test eval ingest run lint format

install:
	python3.11 -m venv .venv && $(PIP) install -r requirements.txt

test:
	$(PY) -m pytest -q

eval:
	$(PY) eval/run_eval.py

ingest:
	$(PY) -m app.ingest

run:
	.venv/bin/uvicorn app.main:app --port 8000

lint:
	.venv/bin/ruff check .

format:
	.venv/bin/ruff format .
