import json

import httpx
import pytest

from app import llm
from app.config import settings
from eval import judge


@pytest.fixture(autouse=True)
def _base_url(monkeypatch):
    monkeypatch.setattr(settings, "llm_base_url", "http://llm.test/v1")


HITS = [{"citation": "41 CFR 301-11.17", "title": "Meals", "text": "A hotel breakfast does not affect per diem."}]


def transport(replies, seen=None):
    it = iter(replies)

    def handler(request):
        body = json.loads(request.content)
        if seen is not None:
            seen.append(body)
        return httpx.Response(200, json={"choices": [{"message": {"content": next(it)}}]})
    return httpx.MockTransport(handler)


def test_extract_json_tolerates_fences_and_noise():
    assert llm.extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert llm.extract_json('Sure! {"a": 1} done') == {"a": 1}
    assert llm.extract_json("no json") is None and llm.extract_json("[1, 2]") is None


def test_faithfulness_score_is_share_of_supported_claims():
    reply = json.dumps({"claims": [{"claim": "a", "supported": True}, {"claim": "b", "supported": False},
                                   {"claim": "c", "supported": True}, {"claim": "d", "supported": True}]})
    seen = []
    out = judge.faithfulness("q", HITS, "ans", "judge-model", transport(["junk", reply], seen))
    assert out["score"] == 0.75 and len(out["claims"]) == 4
    assert seen[0]["model"] == "judge-model"          # the judge model is used, not the generator
    assert "CONTEXT:" in seen[0]["messages"][1]["content"] and "ANSWER: ans" in seen[0]["messages"][1]["content"]
    assert len(seen) == 2                              # one retry after unparsable output


def test_faithfulness_without_claims_or_json_is_not_scored():
    assert judge.faithfulness("q", HITS, "a", "m", transport(['{"claims": []}']))["score"] is None
    assert judge.faithfulness("q", HITS, "a", "m", transport(["x", "y"]))["score"] is None


def test_relevance_is_normalised_and_validated():
    out = judge.relevance("q", "a", "m", reference="r", transport=transport(['{"score": 4, "reason": "ok"}']))
    assert out["score"] == 0.75 and out["raw"] == 4
    assert judge.relevance("q", "a", "m", transport=transport(['{"score": 9}']))["score"] is None
    assert judge.relevance("q", "a", "m", transport=transport(['{"score": "high"}']))["score"] is None
