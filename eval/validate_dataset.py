"""Sanity checks for eval/data/{dev,test}.jsonl. Run: python eval/validate_dataset.py"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app import ingest  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "data")
CATEGORIES = {"factual", "numeric", "multi_section", "ambiguous", "unanswerable", "off_topic",
              "adversarial", "paraphrase"}


def load(split):
    with open(os.path.join(DATA, f"{split}.jsonl")) as f:
        return [json.loads(line) for line in f]


def check(rows, section_ids):
    problems = []
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        problems.append("duplicate ids")
    texts = [r["question"].strip().lower() for r in rows]
    if len(texts) != len(set(texts)):
        problems.append("duplicate question text")
    for r in rows:
        where = f"id {r['id']}"
        if r["category"] not in CATEGORIES:
            problems.append(f"{where}: bad category {r['category']}")
        if r["split"] not in ("dev", "test"):
            problems.append(f"{where}: bad split")
        if r["answerable"] and not r["gold_sections"]:
            problems.append(f"{where}: answerable without gold sections")
        if not r["answerable"] and r["gold_sections"]:
            problems.append(f"{where}: unanswerable but has gold sections")
        if r["gold_mode"] not in ("any", "all"):
            problems.append(f"{where}: bad gold_mode")
        if r["category"] == "multi_section" and (r["gold_mode"] != "all" or len(r["gold_sections"]) < 2):
            problems.append(f"{where}: multi_section needs gold_mode all and >=2 sections")
        for s in r["gold_sections"]:
            if s not in section_ids:
                problems.append(f"{where}: gold section {s} not in corpus")
    return problems


if __name__ == "__main__":
    dev, test = load("dev"), load("test")
    rows = dev + test
    problems = check(rows, {c["section_id"] for c in ingest.load()})
    print(f"{len(rows)} questions: dev={len(dev)} test={len(test)}")
    table = collections.Counter((r["category"], r["split"]) for r in rows)
    for cat in sorted(CATEGORIES):
        print(f"  {cat:14s} dev={table[(cat, 'dev')]:3d} test={table[(cat, 'test')]:3d}")
    print("with gold answer:", sum(1 for r in rows if r["gold_answer"]),
          "| answerable:", sum(r["answerable"] for r in rows),
          "| unanswerable:", sum(not r["answerable"] for r in rows))
    for p in problems:
        print("PROBLEM:", p)
    sys.exit(1 if problems else 0)
