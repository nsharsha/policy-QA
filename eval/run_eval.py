"""Retrieval evaluation: Recall@k and MRR (a hit is any gold section) for bm25, dense and hybrid."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app import ingest  # noqa: E402
from app.retriever import Retriever  # noqa: E402


def evaluate(retriever, questions, mode, ks=(1, 3, 5)):
    ranks = []
    for q in questions:
        got = [h["section_id"] for h in retriever.search(q["question"], k=max(ks), mode=mode)]
        rank = next((i + 1 for i, s in enumerate(got) if s in q["gold"]), None)
        ranks.append(rank)
    n = len(ranks)
    res = {f"recall@{k}": sum(1 for r in ranks if r and r <= k) / n for k in ks}
    res["mrr"] = sum(1 / r for r in ranks if r) / n
    return res, ranks


if __name__ == "__main__":
    chunks = ingest.load()
    ids = {c["section_id"] for c in chunks}
    qs = [json.loads(line) for line in open(os.path.join(os.path.dirname(__file__), "questions.jsonl"))]
    missing = [(q["id"], g) for q in qs for g in q["gold"] if g not in ids]
    assert not missing, f"gold sections not in corpus: {missing}"
    r = Retriever(chunks)
    print(f"{len(qs)} questions, {len(ids)} sections, {len(chunks)} chunks")
    print(f"{'mode':8s} {'R@1':>6s} {'R@3':>6s} {'R@5':>6s} {'MRR':>6s}")
    misses = {}
    for mode in ("bm25", "dense", "hybrid"):
        res, ranks = evaluate(r, qs, mode)
        print(f"{mode:8s} {res['recall@1']:6.3f} {res['recall@3']:6.3f} {res['recall@5']:6.3f} {res['mrr']:6.3f}")
        misses[mode] = [q["id"] for q, rk in zip(qs, ranks, strict=True) if not rk or rk > 5]
    print("questions with no gold section in top 5:", misses)
