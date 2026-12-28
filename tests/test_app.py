import json
import os

import httpx
import pytest
from fastapi.testclient import TestClient

from app import ingest
from app.main import app
from app.qa import build_prompt, call_llm
from eval.run_eval import evaluate


@pytest.fixture(scope="module")
def retriever():
    from app.main import get_retriever
    return get_retriever()


def test_ingest_extracts_sections_with_ids():
    secs = {s["section_id"]: s for s in ingest.parse_sections()}
    assert len(secs) > 200
    assert secs["301-11.13"]["title"].startswith("How does sharing a room")
    assert all(s["paragraphs"] for s in secs.values())


def test_chunks_keep_section_id():
    assert all(c["chunk_id"].startswith(c["section_id"]) for c in ingest.load())


def test_ask_returns_citation_and_highlight():
    client = TestClient(app)
    r = client.post("/ask", json={"question": "Does a free breakfast at the hotel reduce my meal allowance?"})
    assert r.status_code == 200
    body = r.json()
    assert body["citations"][0]["section_id"] == "301-11.17"
    assert body["regulation_version"] == "2024-12-31"
    assert body["citations"][0]["highlights"]


def test_ask_rejects_short_question():
    assert TestClient(app).post("/ask", json={"question": "hi"}).status_code == 422


def test_unknown_section_404():
    assert TestClient(app).get("/sections/999-1.1").status_code == 404


def test_llm_call_uses_context_prompt():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "No. [41 CFR 301-11.17]"}}]})

    out = call_llm("p", base_url="http://llm.test/v1", transport=httpx.MockTransport(handler))
    assert out.startswith("No.")
    assert seen["body"]["temperature"] == 0
    assert "only the context" in build_prompt("q", [{"citation": "c", "title": "t", "text": "x"}])


def test_retrieval_quality_regression(retriever):
    qs = [json.loads(line) for line in open(os.path.join("eval", "questions.jsonl"))]
    res, _ = evaluate(retriever, qs, "dense")
    assert res["recall@5"] >= 0.90
    assert res["mrr"] >= 0.80
