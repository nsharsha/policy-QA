"""Answer assembly: cite the retrieved sections and highlight the best-matching sentences.

Default answers are extractive (no LLM). If LLM_BASE_URL is set, an OpenAI-compatible
chat endpoint is asked to answer from the retrieved text only; citations are still
the retrieved sections, never text produced by the model.
"""
import os
import re

import httpx

from .retriever import tokenize

AS_OF = "2024-12-31"  # eCFR version date of the ingested text


def best_sentences(question, text, n=2):
    sents = re.split(r"(?<=[.;:])\s+(?=[A-Z(§])", text)
    q = set(tokenize(question))
    scored = sorted(((len(q & set(tokenize(s))) / (1 + len(tokenize(s)) ** 0.5), i, s)
                     for i, s in enumerate(sents)), reverse=True)
    top = sorted(scored[:n], key=lambda t: t[1])
    return [s for sc, _, s in top if sc > 0]


def build_prompt(question, hits):
    ctx = "\n\n".join(f"[{h['citation']}] {h['title']}\n{h['text']}" for h in hits)
    return ("Answer the question using only the context. Cite sections like [41 CFR 301-11.4]. "
            "If the context does not contain the answer, say so.\n\n"
            f"Context:\n{ctx}\n\nQuestion: {question}")


def call_llm(prompt, base_url=None, model=None, api_key=None, transport=None):
    base_url = base_url or os.environ["LLM_BASE_URL"]
    r = httpx.Client(transport=transport, timeout=60).post(
        base_url.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {api_key or os.environ.get('LLM_API_KEY', '')}"},
        json={"model": model or os.environ.get("LLM_MODEL", "default"), "temperature": 0,
              "messages": [{"role": "user", "content": prompt}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def answer(retriever, question, k=3, min_score=0.0):
    hits = retriever.search(question, k=k)
    if not hits or hits[0]["score"] <= min_score:
        return {"answer": None, "reason": "no relevant section found", "citations": []}
    top = hits[0]
    highlights = best_sentences(question, top["text"])
    text = highlights and " ".join(highlights) or top["text"][:300]
    if os.environ.get("LLM_BASE_URL"):
        text = call_llm(build_prompt(question, hits))
    return {
        "answer": text,
        "mode": "llm" if os.environ.get("LLM_BASE_URL") else "extractive",
        "regulation_version": AS_OF,
        "citations": [{"citation": h["citation"], "section_id": h["section_id"], "title": h["title"],
                       "score": round(h["score"], 4),
                       "highlights": best_sentences(question, h["text"])} for h in hits],
    }
