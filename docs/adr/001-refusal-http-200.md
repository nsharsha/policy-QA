# ADR-001: A refusal is HTTP 200 with `refused: true`

- **Status:** accepted (v1.1)
- **Context:** v1 returned HTTP 404 when no relevant section was found. v1.1 adds an LLM that can also decline, and an
  evaluation that scores *correct refusals*. A refusal is a normal, intended outcome for off-topic or unanswerable questions.
- **Decision:** `POST /ask` always returns HTTP 200 with an `AnswerResult`. Refusals set `refused: true`, `answer: null`
  and a machine-readable `refusal_reason` (`no_relevant_section`, `citation_check_failed`, `invalid_model_output`, or the
  model's own reason). The retrieved `citations` are still returned so the user can see the nearest sections.
  Infrastructure failures (LLM endpoint down) return **503**, input validation errors **422**, unknown section ids **404**.
- **Consequences:** clients must check `refused`. Monitoring can track refusal rate separately from error rate. 404 keeps
  its REST meaning (missing resource). Trade-off: a naive client that only looks at the status code would show an empty
  answer; the OpenAPI schema documents the field.
- **Alternatives considered:** 404 for refusals (conflates "no answer" with "no resource"); 422 (it is not a client
  validation error); a hidden fallback to extractive mode on LLM failure (rejected: it would silently change quality and
  corrupt evaluation numbers).
