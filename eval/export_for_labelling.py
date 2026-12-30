"""Export answered questions to eval/human_labels/to_label.csv for HUMAN labelling (judge scores are hidden).

Run: python eval/export_for_labelling.py --results eval/results/answers-<tag>.jsonl [--n 40]
Label each row yourself, save as eval/human_labels/labels.csv (same columns):
  human_faithful   Y if EVERY claim in the answer is supported by the context, otherwise N
  human_relevance  1-5 (5 = directly and completely answers the question; see eval/prompts/judge_relevance_v1.txt)
Then run: python eval/judge_validation.py --results eval/results/answers-<tag>.jsonl
Sample: all answers the judge scored below 1.0 for faithfulness (up to n/2) plus a random rest, shuffled.
"""
import argparse
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app import ingest  # noqa: E402
from app.retriever import Retriever  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "human_labels", "to_label.csv")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.results)]
    answered = [r for r in rows if r.get("answer") and r.get("faithfulness", {}).get("score") is not None]
    rng = random.Random(args.seed)
    flagged = [r for r in answered if r["faithfulness"]["score"] < 1.0]
    rest = [r for r in answered if r["faithfulness"]["score"] == 1.0]
    rng.shuffle(flagged)
    rng.shuffle(rest)
    pick = flagged[: args.n // 2]
    pick += rest[: args.n - len(pick)]
    rng.shuffle(pick)
    retriever = Retriever(ingest.load())
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "answer", "context", "human_faithful", "human_relevance", "notes"])
        for r in pick:
            hits = retriever.search(r["question"], k=3)
            ctx = "\n\n".join(f"[{h['citation']}] {h['title']}\n{h['text']}" for h in hits)
            w.writerow([r["id"], r["question"], r["answer"], ctx, "", "", ""])
    print(f"wrote {len(pick)} rows to {OUT} ({len(flagged)} judge-flagged available, {len(rest)} fully-faithful available)")
