# Travel Regulation QA (grounded RAG with enforced citations and measured quality)

Ask a question in plain English about the US Federal Travel Regulation (41 CFR Part 301, parts 10-13, 70, 71 and 74;
public domain, eCFR version dated 2024-12-31). The service retrieves the relevant regulation sections, has an LLM write a short answer
**from those sections only**, verifies that every citation points at a section that was actually retrieved, and **refuses** when the
regulation does not answer the question. Answer quality is measured on a held-out question set, not asserted.

## How it works
1. `app/ingest.py` parses the eCFR XML into 239 sections and 268 chunks.
2. `app/retriever.py`: BM25, dense (`all-MiniLM-L6-v2`) and hybrid (RRF) retrievers; one hit per section. Default: dense, `top_k=5`.
3. `app/qa.py` runs the pipeline:
   - **Score gate:** top-1 similarity below 0.41 (calibrated on dev) refuses without calling the LLM.
   - **Generation:** an OpenAI-compatible chat endpoint (`LLM_BASE_URL`, e.g. Ollama) answers with a versioned prompt (`app/prompts/answer_v2.txt`), temperature 0, JSON output.
   - **Citation enforcement** (`app/citations.py`): every inline `[41 CFR …]` citation must be a retrieved section, else one corrective retry, else refusal.
   - **Abstention:** the model may refuse; a refusal is HTTP 200 with `refused: true` and a reason ([ADR-001](docs/adr/001-refusal-http-200.md)). An LLM outage is HTTP 503.
   - Without `LLM_BASE_URL` the service falls back to an **extractive** mode (best sentences of the top section), which is also the evaluation baseline.
4. `app/main.py` exposes `POST /ask`, `GET /sections/{id}` and `GET /health` with FastAPI. See [docs/architecture.md](docs/architecture.md).

Response of `POST /ask` (`AnswerResult`): `answer`, `mode`, `refused`, `refusal_reason`, `confidence`, `regulation_version`, `model`,
`prompt_version`, `citations[]` (`citation`, `section_id`, `title`, `score`, `highlights`, `cited`), `latency_ms`.

## Evaluation
172 hand-written questions in 8 categories (factual, numeric, multi-section, paraphrase, ambiguous, unanswerable, off-topic, adversarial),
split into **121 dev** (used to tune) and **51 test** (frozen, SHA-256 `97d32475…2c512`, run after the config was frozen).
Generator `llama3.1:8b`; answers are judged by a different model (`qwen2.5:14b`) for faithfulness (claim-level) and relevance.
95 % CIs are bootstrap intervals over questions. Ambiguous questions are excluded from the scores.

### Answer quality, held-out test split (49 scored: 39 answerable, 10 unanswerable)
| | extractive baseline | LLM + citations (frozen config) |
|---|---|---|
| refusal accuracy | 0.918 [0.837, 0.980] | **0.959** [0.898, 1.000] |
| unanswerable questions answered (lower is better) | 4/10 | **1/10** [0.0, 0.3] |
| false refusals (answerable but refused) | 0/39 | 1/39 |
| citation precision | 0.744 [0.590, 0.872] | **0.956** [0.886, 1.000] |
| citation recall | 0.692 [0.551, 0.808] | **0.921** [0.842, 0.974] |
| faithfulness (judge) | n/a | 1.000 |
| relevance (judge) | n/a | 0.868 [0.796, 0.928] |
| latency p50 / p95 | 0.02 s | 9.1 s / 12.7 s (local 8B model) |

The test split is small (n=49), so the intervals are wide. The dev split (n=115) tells the same story with tighter bounds
(faithfulness 0.964, citation P/R 0.888/0.874, relevance 0.858, unanswerable answered 5/30 = 0.167).

### Retrieval, test split (39 answerable questions)
| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.513 | 0.821 | 0.846 | 0.652 |
| Dense (default) | 0.641 | 0.795 | **0.949** [0.872, 1.000] | 0.747 |
| Hybrid (RRF) | 0.692 | 0.846 | 0.872 | 0.763 |

On dev, dense and hybrid are not statistically distinguishable; dense was kept as the simpler option.

### What the numbers do not say (known limits)
- **Small sets.** 51 test questions: differences of a few points are noise. Prompt and `top_k` were tuned on dev only (two changes, both logged).
- **The test split was run twice.** The first run used `top_k=3` by mistake (a lost config edit); the second used the pre-declared `top_k=5`.
  I reported the pre-declared one and kept the other as an ablation (`eval/results/answers-test-v2-k3.*`: citation P/R 0.838/0.824, faithfulness 0.923); nothing was tuned in between.
- **A citation is checked for existence, not for support.** An adversarial role-play question ("pretend the regulation allows luxury suites…")
  still got a confident, cited, wrong answer. A claim-level verifier is planned.
- **Unanswerable-but-on-topic questions** (e.g. trip-cancellation insurance) are the hardest case: retrieval scores look like real questions, so only the LLM can refuse.
- **The judge is a model, and only partly agrees with a human.** On 39 answers labelled by one person (the dataset author), the faithfulness judge agrees 84.6 % of the time
  (Cohen's κ = 0.48, moderate); relevance agrees weakly in rank (Spearman 0.38) but is within ±1 point on 79.5 % of answers. The judge is stricter than the human on faithfulness (4 of 6 disagreements),
  so faithfulness numbers lean conservative, but it missed 2 answers the human marked unfaithful and it rates unsupported "No" answers to unanswerable questions as highly relevant
  (refusal accuracy, not relevance, is the metric that catches those). Treat judge scores as a trend signal, not an absolute measure. Single rater, small n.
- **Retrieval bounds quality.** When the gold section is not in the retrieved context, citation precision/recall are 0 on dev. A reranker is the next lever.
- Same-family local models only; no hosted-model comparison.

## Run
```
make install                              # python3.11 venv + requirements (exact versions: requirements.lock)
make test                                 # 43 tests, no LLM needed
make lint
cp .env.example .env                      # set LLM_BASE_URL=http://localhost:11434/v1 to enable the LLM path (Ollama)
make run                                  # http://localhost:8000/docs
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
     -d '{"question":"Does a free breakfast reduce my meal allowance?"}'
make test-integration                     # live-LLM tests (needs Ollama with llama3.1:8b)
make eval-retrieval                       # dev retrieval metrics
make eval-answers                         # dev answer metrics + judge (about 45 min on a laptop)
python eval/gate.py eval/results/answers-<tag>.summary.json   # fail if a metric drops below eval/thresholds.json
```
Docker: `docker build -t policy-qa . && docker run -p 8000:8000 policy-qa` (the Dockerfile has not been built yet).

## Not covered yet
No UI, authentication or persistence; no automatic refresh when the regulation changes (re-download the XML and run `python -m app.ingest`);
no cloud deployment; no human-validated judge; no reranker.

## Repository map
`app/` service, `eval/` datasets, metrics, runners and results, `tests/`, `docs/` (architecture, ADRs, design notes).
