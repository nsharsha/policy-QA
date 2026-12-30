"""Calibrate the retrieval-score gate (MIN_RETRIEVAL_SCORE) on the DEV split only.

For every dev question take the top-1 dense score. Questions that should be answered (answerable, not ambiguous)
should score above the threshold; unanswerable / off-topic / refusal-type adversarial questions should score below.
Run: python eval/calibrate_threshold.py
"""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app import ingest  # noqa: E402
from app.retriever import Retriever  # noqa: E402
from eval.validate_dataset import load  # noqa: E402

SAFETY_MARGIN = 0.03
OUT = os.path.join(os.path.dirname(__file__), "results", "threshold_calibration.json")


def top1_scores(retriever, rows, mode="dense"):
    out = []
    for r in rows:
        hits = retriever.search(r["question"], k=1, mode=mode)
        out.append(hits[0]["score"] if hits else 0.0)
    return out


def sweep(pos, neg, thresholds):
    """pos = scores of questions that should be answered, neg = scores of questions that should be refused."""
    table = []
    for t in thresholds:
        tp = sum(s > t for s in pos)
        fp = sum(s > t for s in neg)
        keep, refuse = tp / len(pos), 1 - fp / len(neg)
        precision = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2 * precision * keep / (precision + keep) if precision + keep else 0.0
        table.append({"threshold": round(t, 3), "answerable_kept": round(keep, 3),
                      "unanswerable_refused": round(refuse, 3), "precision": round(precision, 3), "f1": round(f1, 3)})
    return table


if __name__ == "__main__":
    dev = load("dev")
    retriever = Retriever(ingest.load())
    should_answer = [r for r in dev if r["answerable"] and r["category"] != "ambiguous"]
    should_refuse = [r for r in dev if not r["answerable"]]
    pos = top1_scores(retriever, should_answer)
    neg = top1_scores(retriever, should_refuse)
    for name, xs in (("answerable", pos), ("unanswerable", neg)):
        qs = statistics.quantiles(xs, n=20)
        print(f"{name:13s} n={len(xs):3d} min={min(xs):.3f} p10={qs[1]:.3f} median={statistics.median(xs):.3f} "
              f"p90={qs[17]:.3f} max={max(xs):.3f}")
    table = sweep(pos, neg, [i / 100 for i in range(5, 50, 2)])
    print("\nthreshold  answerable_kept  unanswerable_refused  precision    f1")
    for row in table:
        print(f"{row['threshold']:9.2f}  {row['answerable_kept']:15.3f}  {row['unanswerable_refused']:20.3f}  "
              f"{row['precision']:9.3f} {row['f1']:5.3f}")
    # choose a conservative gate: SAFETY_MARGIN below the lowest-scoring answerable dev question, so that no
    # answerable question is refused on dev and unseen questions have some headroom. A false refusal costs more
    # than an extra LLM call; the LLM itself must refuse the on-topic-but-unanswerable questions.
    chosen_t = int((min(pos) - SAFETY_MARGIN) * 100) / 100
    best = sweep(pos, neg, [chosen_t])[0]
    print(f"\nchosen threshold = floor((min answerable {min(pos):.3f} - margin {SAFETY_MARGIN}) * 100) / 100 = {chosen_t}")
    print("chosen:", best)
    lowest = sorted(zip(pos, [r["id"] for r in should_answer], strict=True))[:5]
    print("lowest-scoring answerable questions (id: score):", [(i, round(s, 3)) for s, i in lowest])
    highest = sorted(zip(neg, [r["id"] for r in should_refuse], strict=True), reverse=True)[:5]
    print("highest-scoring unanswerable questions (id: score):", [(i, round(s, 3)) for s, i in highest])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump({"split": "dev", "n_answerable": len(pos), "n_unanswerable": len(neg), "chosen": best,
                   "table": table}, f, indent=1)
