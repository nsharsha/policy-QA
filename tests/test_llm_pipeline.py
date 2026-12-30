"""Unit tests for the LLM path, citation validation and refusal logic (no model download, no network)."""
import json

import httpx
import pytest

from app import citations, llm, qa
from app.config import settings
from app.prompts import load_prompt
from app.schemas import LLMOutput

HITS = [
    {"section_id": "301-11.17", "citation": "41 CFR 301-11.17", "title": "Free breakfast",
     "text": "Deduct the breakfast portion of M&IE when a meal is provided. Other rules apply.", "score": 0.8},
    {"section_id": "301-11.18", "citation": "41 CFR 301-11.18", "title": "Other meals",
     "text": "Lunch deductions work differently.", "score": 0.5},
]


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits

    def search(self, question, k=5, mode="dense"):
        return self.hits[:k]


def mock_transport(replies, seen=None):
    """Return an httpx transport that answers with the given message contents, one per call."""
    it = iter(replies)

    def handler(request):
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": next(it)}}]})
    return httpx.MockTransport(handler)


GOOD = json.dumps({"answer": "Yes, deduct breakfast [41 CFR 301-11.17].", "citations": ["301-11.17"],
                   "confidence": "high", "refused": False, "reason": None})


@pytest.fixture(autouse=True)
def _llm_settings(monkeypatch):
    monkeypatch.setattr(settings, "llm_base_url", "http://llm.test/v1")
    monkeypatch.setattr(settings, "min_retrieval_score", 0.0)


# --- prompt / config -------------------------------------------------------------------------------
def test_prompt_is_versioned_and_context_only():
    assert settings.prompt_version == "answer_v1"
    assert "ONLY the context" in load_prompt(settings.prompt_version)


# --- parsing -----------------------------------------------------------------------------------------
def test_parse_plain_fenced_and_wrapped_json():
    assert llm.parse_output(GOOD).citations == ["301-11.17"]
    assert llm.parse_output("```json\n" + GOOD + "\n```").confidence == "high"
    assert llm.parse_output("Here you go: " + GOOD + " hope it helps").refused is False
    assert llm.parse_output("not json") is None


def test_citation_ids_are_normalised():
    out = LLMOutput(answer="x", citations=["[41 CFR 301-11.17]", "41 CFR 301-11.17", "301-10.110"])
    assert out.citations == ["301-11.17", "301-10.110"]


# --- citation validation ---------------------------------------------------------------------------------
def test_validate_accepts_cited_retrieved_section():
    ok, problems = citations.validate(llm.parse_output(GOOD), {"301-11.17"})
    assert ok and not problems


def test_inline_ids_accept_subsections_and_multiple_ids():
    # regression (found in the first dev run): models cite "[41 CFR 301-11.11(a)]"; a strict regex refused 9 good answers
    assert citations.inline_ids("Book via the agency [41 CFR 301-11.11(a)].") == {"301-11.11"}
    assert citations.inline_ids("See [41 CFR 301-11.1(c)(2)] and [41 CFR 301-11.2].") == {"301-11.1", "301-11.2"}
    assert citations.inline_ids("Both apply [41 CFR 301-11.1, 301-11.2].") == {"301-11.1", "301-11.2"}
    assert citations.inline_ids("No bracket 301-11.1 here, or [see 301-11.1].") == set()


def test_validate_accepts_subsection_citation():
    out = LLMOutput(answer="Yes [41 CFR 301-11.200(a)].", citations=["301-11.200"])
    assert citations.validate(out, {"301-11.200"}) == (True, [])


def test_validate_rejects_missing_inline_citation():
    out = LLMOutput(answer="Deduct breakfast.", citations=["301-11.17"])
    ok, problems = citations.validate(out, {"301-11.17"})
    assert not ok and "no inline citation" in problems[0]


def test_validate_rejects_fabricated_section():
    out = LLMOutput(answer="See [41 CFR 301-99.9].", citations=["301-99.9"])
    ok, problems = citations.validate(out, {"301-11.17"})
    assert not ok and "301-99.9" in problems[-1]


# --- LLM client -----------------------------------------------------------------------------------------
def test_llm_request_uses_context_prompt_and_temperature_zero():
    seen = []
    out = llm.generate("Does breakfast matter?", HITS, transport=mock_transport([GOOD], seen))
    body = seen[0]
    assert out.answer.startswith("Yes")
    assert body["temperature"] == 0 and body["response_format"] == {"type": "json_object"}
    assert "[41 CFR 301-11.17] Free breakfast" in body["messages"][1]["content"]
    assert "Does breakfast matter?" in body["messages"][1]["content"]


def test_no_authorization_header_when_api_key_is_empty(monkeypatch):
    # regression: "Bearer " with an empty key is an illegal header on a real connection (found against Ollama)
    monkeypatch.setattr(settings, "llm_api_key", "")
    headers = {}

    def handler(request):
        headers.update(request.headers)
        return httpx.Response(200, json={"choices": [{"message": {"content": GOOD}}]})
    llm.chat([{"role": "user", "content": "x"}], transport=httpx.MockTransport(handler))
    assert "authorization" not in headers
    monkeypatch.setattr(settings, "llm_api_key", "k")
    llm.chat([{"role": "user", "content": "x"}], transport=httpx.MockTransport(handler))
    assert headers["authorization"] == "Bearer k"


def test_invalid_json_is_retried_once_then_refused():
    seen = []
    out = llm.generate("q", HITS, transport=mock_transport(["nope", "still nope"], seen))
    assert len(seen) == 2 and out.refused and out.reason == "invalid_model_output"
    assert "not valid JSON" in seen[1]["messages"][1]["content"]


def test_http_error_raises_llm_error():
    t = httpx.MockTransport(lambda r: httpx.Response(500, text="boom"))
    with pytest.raises(llm.LLMError):
        llm.chat([{"role": "user", "content": "x"}], transport=t)


# --- pipeline ----------------------------------------------------------------------------------------------
def test_answer_llm_marks_which_sections_were_cited():
    res = qa.answer(FakeRetriever(HITS), "q?", transport=mock_transport([GOOD]))
    assert res.mode == "llm" and not res.refused and res.model == settings.llm_model
    assert res.prompt_version == "answer_v1"
    assert [c.cited for c in res.citations] == [True, False]
    assert res.citations[0].section_id == "301-11.17"  # citations come from retrieval


def test_fabricated_citation_gets_one_corrective_retry():
    bad = json.dumps({"answer": "Yes [41 CFR 301-99.9].", "citations": ["301-99.9"], "refused": False})
    seen = []
    res = qa.answer(FakeRetriever(HITS), "q?", transport=mock_transport([bad, GOOD], seen))
    assert not res.refused and len(seen) == 2
    assert "301-99.9" in seen[1]["messages"][1]["content"]


def test_persistent_citation_failure_refuses():
    bad = json.dumps({"answer": "No citation here.", "citations": [], "refused": False})
    res = qa.answer(FakeRetriever(HITS), "q?", transport=mock_transport([bad, bad]))
    assert res.refused and res.refusal_reason == "citation_check_failed"
    assert res.answer is None and res.citations  # retrieval citations are still shown


def test_model_refusal_is_passed_through():
    refusal = json.dumps({"answer": None, "citations": [], "refused": True, "reason": "not in context"})
    res = qa.answer(FakeRetriever(HITS), "q?", transport=mock_transport([refusal]))
    assert res.refused and res.refusal_reason == "not in context"


def test_low_retrieval_score_refuses_without_calling_llm():
    calls = []
    res = qa.answer(FakeRetriever(HITS), "q?", min_score=0.9, transport=mock_transport([GOOD], calls))
    assert res.refused and res.refusal_reason == "no_relevant_section" and not calls


def test_no_hits_refuses():
    assert qa.answer(FakeRetriever([]), "q?").refused


def test_extractive_mode_when_llm_disabled(monkeypatch):
    monkeypatch.setattr(settings, "llm_base_url", None)
    res = qa.answer(FakeRetriever(HITS), "Does a free breakfast matter?")
    assert res.mode == "extractive" and res.answer and not res.refused and res.model is None
