"""LLM-as-judge for answer quality. The judge model should differ from the generator model (self-preference bias)."""
import os

from app import llm

PROMPTS = os.path.join(os.path.dirname(__file__), "prompts")
FAITHFULNESS_PROMPT = "judge_faithfulness_v1"
RELEVANCE_PROMPT = "judge_relevance_v1"


def _prompt(name):
    with open(os.path.join(PROMPTS, f"{name}.txt")) as f:
        return f.read().strip()


def _ask(system, user, model, transport=None):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for _ in range(2):  # one retry on unparsable output
        data = llm.extract_json(llm.chat(messages, transport=transport, model=model))
        if data is not None:
            return data
    return None


def faithfulness(question, hits, answer, model, transport=None):
    """Share of the answer's claims that the retrieved context supports. Returns dict(score, claims) or score=None."""
    context = "\n\n".join(f"[{h['citation']}] {h['title']}\n{h['text']}" for h in hits)
    user = f"CONTEXT:\n{context}\n\nQUESTION: {question}\n\nANSWER: {answer}"
    data = _ask(_prompt(FAITHFULNESS_PROMPT), user, model, transport)
    claims = data.get("claims") if data else None
    if not isinstance(claims, list):
        return {"score": None, "claims": [], "error": "unparsable"}
    claims = [c for c in claims if isinstance(c, dict) and "supported" in c]
    if not claims:
        return {"score": None, "claims": [], "error": "no_claims"}
    supported = sum(1 for c in claims if c["supported"] is True)
    return {"score": supported / len(claims), "claims": claims}


def relevance(question, answer, model, reference=None, transport=None):
    """Answer relevance normalised to 0..1 from a 1-5 rubric. Returns dict(score, raw, reason) or score=None."""
    user = f"QUESTION: {question}\n\nANSWER: {answer}"
    if reference:
        user += f"\n\nREFERENCE answer: {reference}"
    data = _ask(_prompt(RELEVANCE_PROMPT), user, model, transport)
    try:
        raw = int(data["score"])
    except (TypeError, KeyError, ValueError):
        return {"score": None, "raw": None, "error": "unparsable"}
    if not 1 <= raw <= 5:
        return {"score": None, "raw": raw, "error": "out_of_range"}
    return {"score": (raw - 1) / 4, "raw": raw, "reason": data.get("reason")}
