"""Answer assembly: retrieve, gate on relevance, answer (extractive or LLM), validate citations.

Default answers are extractive (no LLM). If LLM_BASE_URL is set, an OpenAI-compatible chat endpoint answers from the
retrieved text only. Citations in the response are always the retrieved sections, never text produced by the model.
"""
import re
import time

from . import citations as cit
from . import llm
from .config import settings
from .retriever import tokenize
from .schemas import AnswerResult, Citation


def best_sentences(question, text, n=2):
    sents = re.split(r"(?<=[.;:])\s+(?=[A-Z(§])", text)
    q = set(tokenize(question))
    scored = sorted(((len(q & set(tokenize(s))) / (1 + len(tokenize(s)) ** 0.5), i, s)
                     for i, s in enumerate(sents)), reverse=True)
    top = sorted(scored[:n], key=lambda t: t[1])
    return [s for sc, _, s in top if sc > 0]


def _citations(question, hits, cited_ids=None):
    return [Citation(citation=h["citation"], section_id=h["section_id"], title=h["title"],
                     score=round(h["score"], 4), highlights=best_sentences(question, h["text"]),
                     cited=None if cited_ids is None else h["section_id"] in cited_ids)
            for h in hits]


def _refused(reason, mode, t0, hits=(), question="", cited_ids=None):
    return AnswerResult(answer=None, mode=mode, refused=True, refusal_reason=reason,
                        regulation_version=settings.regulation_version,
                        model=settings.llm_model if mode == "llm" else None,
                        prompt_version=settings.prompt_version if mode == "llm" else None,
                        citations=_citations(question, hits, cited_ids),
                        latency_ms=int((time.perf_counter() - t0) * 1000))


def _llm_answer(question, hits, t0, transport=None):
    ids = {h["section_id"] for h in hits}
    out = llm.generate(question, hits, transport=transport)
    if not out.refused:
        ok, problems = cit.validate(out, ids)
        if not ok:  # one corrective retry, then refuse
            out = llm.generate(question, hits, feedback="; ".join(problems), transport=transport)
            ok, problems = (False, []) if out.refused else cit.validate(out, ids)
            if not out.refused and not ok:
                return _refused("citation_check_failed", "llm", t0, hits, question)
    if out.refused:
        return _refused(out.reason or "model_refused", "llm", t0, hits, question)
    cited = cit.inline_ids(out.answer) | set(out.citations)
    return AnswerResult(answer=out.answer, mode="llm", confidence=out.confidence,
                        regulation_version=settings.regulation_version, model=settings.llm_model,
                        prompt_version=settings.prompt_version, citations=_citations(question, hits, cited),
                        latency_ms=int((time.perf_counter() - t0) * 1000))


def answer(retriever, question, k=None, mode=None, min_score=None, use_llm=None, transport=None):
    t0 = time.perf_counter()
    k = k or settings.top_k
    min_score = settings.min_retrieval_score if min_score is None else min_score
    use_llm = bool(settings.llm_base_url) if use_llm is None else use_llm
    hits = retriever.search(question, k=k, mode=mode or settings.retrieval_mode)
    kind = "llm" if use_llm else "extractive"
    if not hits or hits[0]["score"] <= min_score:
        return _refused("no_relevant_section", kind, t0, hits, question)
    if use_llm:
        return _llm_answer(question, hits, t0, transport)
    top = hits[0]
    highlights = best_sentences(question, top["text"])
    text = " ".join(highlights) or top["text"][:300]
    return AnswerResult(answer=text, mode="extractive", regulation_version=settings.regulation_version,
                        citations=_citations(question, hits),
                        latency_ms=int((time.perf_counter() - t0) * 1000))
