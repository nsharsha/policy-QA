"""Retrieval evaluation on the labelled dataset.

Run: python eval/run_retrieval_eval.py [--split dev|test|all] [--modes bm25,dense,hybrid] [--k 5]
Scores answerable questions (ambiguous ones are reported separately). Writes eval/results/retrieval-<split>-<date>.json.
"""
import argparse
import datetime
import hashlib
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app import ingest  # noqa: E402
from app.retriever import Retriever  # noqa: E402
from eval import metrics as M  # noqa: E402
from eval.validate_dataset import DATA, load  # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), "results")


def dataset_sha(split):
    parts = ["dev", "test"] if split == "all" else [split]
    h = hashlib.sha256()
    for p in parts:
        with open(os.path.join(DATA, f"{p}.jsonl"), "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def score_question(retriever, row, mode, k):
    t = time.perf_counter()
    ranked = [h["section_id"] for h in retriever.search(row["question"], k=k, mode=mode)]
    latency_ms = (time.perf_counter() - t) * 1000
    g, gm = row["gold_sections"], row["gold_mode"]
    out = {"id": row["id"], "category": row["category"], "ranked": ranked, "latency_ms": latency_ms,
           "mrr": M.reciprocal_rank(ranked, g, gm), "ndcg": M.ndcg_at_k(ranked, g, k),
           "coverage": M.coverage_at_k(ranked, g, k)}
    for kk in (1, 3, 5):
        if kk <= k:
            out[f"hit@{kk}"] = float(M.hit_at_k(ranked, g, kk, gm))
    return out


def summarise(scored, k):
    keys = [f"hit@{kk}" for kk in (1, 3, 5) if kk <= k] + ["mrr", "ndcg", "coverage"]
    summary = {"n": len(scored)}
    for key in keys:
        vals = [s[key] for s in scored]
        lo, hi = M.bootstrap_ci(vals)
        summary[key] = {"mean": round(statistics.fmean(vals), 4), "ci95": [round(lo, 4), round(hi, 4)]}
    lat = [s["latency_ms"] for s in scored]
    summary["latency_ms"] = {"p50": round(M.percentile(lat, 50), 1), "p95": round(M.percentile(lat, 95), 1)}
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--modes", default="bm25,dense,hybrid")
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    rows = load("dev") + load("test") if args.split == "all" else load(args.split)
    answerable = [r for r in rows if r["answerable"] and r["category"] != "ambiguous"]
    retriever = Retriever(ingest.load())
    retriever.search("warm up", k=1, mode="dense")  # load the embedding model before timing
    result = {"split": args.split, "dataset_sha256": dataset_sha(args.split), "k": args.k,
              "date": datetime.date.today().isoformat(), "n_questions": len(answerable), "modes": {}}
    print(f"split={args.split} questions={len(answerable)} (answerable, ambiguous excluded)")
    print(f"{'mode':8s} {'R@1':>6s} {'R@3':>6s} {'R@5':>6s} {'MRR':>6s} {'nDCG':>6s}  R@5 95% CI      p50/p95 ms")
    for mode in args.modes.split(","):
        scored = [score_question(retriever, r, mode, args.k) for r in answerable]
        s = summarise(scored, args.k)
        by_cat = {}
        for c in sorted({x["category"] for x in scored}):
            by_cat[c] = summarise([x for x in scored if x["category"] == c], args.k)
        result["modes"][mode] = {"overall": s, "by_category": by_cat, "per_question": scored}
        lo, hi = s["hit@5"]["ci95"]
        print(f"{mode:8s} {s['hit@1']['mean']:6.3f} {s['hit@3']['mean']:6.3f} {s['hit@5']['mean']:6.3f} "
              f"{s['mrr']['mean']:6.3f} {s['ndcg']['mean']:6.3f}  [{lo:.3f},{hi:.3f}]  "
              f"{s['latency_ms']['p50']:.0f}/{s['latency_ms']['p95']:.0f}")
    print("\nR@5 by category:")
    cats = sorted({c for m in result["modes"].values() for c in m["by_category"]})
    print(f"{'category':14s} " + " ".join(f"{m:>14s}" for m in result["modes"]))
    for c in cats:
        cells = []
        for m in result["modes"].values():
            x = m["by_category"].get(c)
            cells.append(f"{x['hit@5']['mean']:6.3f} (n={x['n']:2d})" if x else " " * 14)
        print(f"{c:14s} " + " ".join(f"{cell:>14s}" for cell in cells))
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"retrieval-{args.split}-{result['date']}.json")
    with open(out, "w") as f:
        json.dump(result, f)
    print("saved", out)


if __name__ == "__main__":
    main()
