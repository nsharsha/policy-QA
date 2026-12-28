# Travel Regulation QA (retrieval-grounded document QA with citations)

Ask a question in plain English about the US Federal Travel Regulation (41 CFR Part 301, parts 10-13, 70, 71 and 74;
public domain, eCFR version dated 2024-12-31). The service returns the best-matching **regulation sections**, the
**sentences that match the question** (highlights), and the **version date** of the text, so every answer can be traced to a source.

## How it works
1. `app/ingest.py` parses the eCFR XML into 239 sections and 268 chunks (a section is split only if it exceeds about 220 words).
2. `app/retriever.py` offers three retrievers: BM25, dense (`all-MiniLM-L6-v2`) and hybrid (reciprocal rank fusion). Results are de-duplicated to one hit per section.
3. `app/qa.py` builds the answer. Default is **extractive** (best sentences of the top section). If `LLM_BASE_URL` is set, an
   OpenAI-compatible chat endpoint answers from the retrieved text only (temperature 0). Citations always come from retrieval, never from the model.
4. `app/main.py` exposes `POST /ask`, `GET /sections/{id}` and `GET /health` with FastAPI.

## Evaluation (`eval/run_eval.py`)
54 hand-written, paraphrased questions (`eval/questions.jsonl`), each with the section(s) that answer it. A hit is any gold section.

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.593 | 0.833 | 0.870 | 0.704 |
| Dense (default) | 0.778 | 0.889 | 0.944 | 0.842 |
| Hybrid (RRF) | 0.741 | 0.889 | 0.907 | 0.816 |

Limits: small question set written by one person; retrieval is measured, **answer text is not scored**; the LLM path is only unit-tested
with a mocked endpoint. The three retrievers were compared once on this set, and the default was chosen from that comparison.

## Run
```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q            # 7 tests
.venv/bin/python eval/run_eval.py        # metrics above
.venv/bin/uvicorn app.main:app --port 8000
curl -X POST localhost:8000/ask -H 'content-type: application/json' -d '{"question":"Does a free breakfast reduce my meal allowance?"}'
```
Docker: `docker build -t policy-qa . && docker run -p 8000:8000 policy-qa` (the Dockerfile has not been built in the authoring environment).

## Not covered
No UI, no authentication, no automatic refresh when the regulation changes (re-download the XML and run `python -m app.ingest`),
no cloud deployment, no answer-quality scoring.
