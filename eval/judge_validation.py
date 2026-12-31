"""Compare the LLM judge with human labels (Cohen's kappa for faithfulness, Spearman for relevance).

Run: python eval/judge_validation.py --results eval/results/answers-<tag>.jsonl
Reads eval/human_labels/labels.csv (see export_for_labelling.py) and writes eval/results/judge_validation.json.
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eval import metrics as M  # noqa: E402

LABELS = os.path.join(os.path.dirname(__file__), "human_labels", "labels.csv")
YES, NO = {"Y", "1"}, {"N", "0"}  # accept Y/N or 1/0 for the faithfulness column
OUT = os.path.join(os.path.dirname(__file__), "results", "judge_validation.json")


def compare(human_rows, judged_by_id):
    hf, jf, hr, jr, used = [], [], [], [], 0
    for h in human_rows:
        j = judged_by_id.get(int(h["id"]))
        if not j or h["human_faithful"].strip().upper() not in YES | NO or not h["human_relevance"].strip():
            continue
        used += 1
        hf.append(h["human_faithful"].strip().upper() in YES)
        jf.append(j["faithfulness"]["score"] == 1.0)       # judge says fully faithful
        hr.append(int(h["human_relevance"]))
        jr.append(j["relevance"]["raw"])
    if used < 2:
        raise SystemExit("not enough labelled rows")
    return {"n": used, "faithfulness_kappa": round(M.cohen_kappa(hf, jf), 3),
            "faithfulness_agreement": round(sum(a == b for a, b in zip(hf, jf, strict=True)) / used, 3),
            "relevance_spearman": round(M.spearman(hr, jr), 3),
            "relevance_within_1": round(sum(abs(a - b) <= 1 for a, b in zip(hr, jr, strict=True)) / used, 3),
            "human_fully_faithful_share": round(sum(hf) / used, 3), "judge_fully_faithful_share": round(sum(jf) / used, 3)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    args = ap.parse_args()
    judged = {r["id"]: r for r in map(json.loads, open(args.results)) if r.get("faithfulness") and r.get("relevance")}
    result = compare(list(csv.DictReader(open(LABELS, encoding="utf-8"))), judged)
    print(json.dumps(result, indent=1))
    with open(OUT, "w") as f:
        json.dump(result, f, indent=1)
