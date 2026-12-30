import pytest

from app import ingest, qa
from app.config import settings
from eval.validate_dataset import check, load


def test_dataset_is_valid_and_large_enough():
    dev, test = load("dev"), load("test")
    rows = dev + test
    assert len(rows) >= 150
    assert check(rows, {c["section_id"] for c in ingest.load()}) == []
    assert not {r["id"] for r in dev} & {r["id"] for r in test}  # no leakage between splits
    assert sum(1 for r in rows if not r["answerable"]) >= 30
    assert sum(1 for r in rows if r["gold_answer"]) >= 60


@pytest.fixture(scope="module")
def retriever():
    from app.main import get_retriever
    return get_retriever()


@pytest.mark.parametrize("question", ["What is the capital of France?", "How do I bake sourdough bread?"])
def test_score_gate_refuses_offtopic_without_calling_the_llm(retriever, question, monkeypatch):
    monkeypatch.setattr(settings, "llm_base_url", "http://never-called.invalid/v1")  # would raise if used
    res = qa.answer(retriever, question)
    assert res.refused and res.refusal_reason == "no_relevant_section"


def test_score_gate_keeps_a_real_question(retriever, monkeypatch):
    monkeypatch.setattr(settings, "llm_base_url", None)
    assert not qa.answer(retriever, "Does a free breakfast at the hotel reduce my meal allowance?").refused


def test_regression_gate_flags_a_drop_and_a_rise():
    from eval.gate import check
    summary = {"faithfulness": 0.90, "refusal": {"false_refusal_rate": 0.10}}
    thresholds = {"faithfulness": {"min": 0.93}, "false_refusal_rate": {"max": 0.06}}
    assert len(check(summary, thresholds)) == 2
    assert check({"faithfulness": 0.95, "refusal": {"false_refusal_rate": 0.03}}, thresholds) == []
