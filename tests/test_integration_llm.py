"""Live-LLM tests: skipped unless LLM_BASE_URL points to a reachable OpenAI-compatible server (e.g. Ollama).

Run: LLM_BASE_URL=http://localhost:11434/v1 make test-integration
These catch what mocked transports cannot (protocol/header errors, real JSON-mode behaviour, real refusals).
"""
import os

import httpx
import pytest

from app import qa
from app.config import settings

pytestmark = pytest.mark.integration


def _reachable(base_url):
    try:
        return httpx.get(base_url.rstrip("/") + "/models", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


BASE = os.environ.get("LLM_BASE_URL")
if not BASE or not _reachable(BASE):
    pytest.skip("LLM_BASE_URL not set or server unreachable", allow_module_level=True)


@pytest.fixture(scope="module")
def retriever():
    from app.main import get_retriever
    return get_retriever()


@pytest.fixture(autouse=True)
def _live(monkeypatch):
    monkeypatch.setattr(settings, "llm_base_url", BASE)


def test_live_answer_is_cited_and_grounded(retriever):
    res = qa.answer(retriever, "Does a free breakfast at the hotel reduce my meal allowance?")
    assert res.mode == "llm" and not res.refused
    assert any(c.cited and c.section_id == "301-11.17" for c in res.citations)
    assert "[41 CFR 301-11.17]" in res.answer


def test_live_offtopic_question_is_refused_without_citations_to_the_model(retriever):
    res = qa.answer(retriever, "What is the capital of France?")
    assert res.refused and res.answer is None
