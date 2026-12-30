"""Answer-quality evaluation: generation + deterministic metrics + LLM judge.

Run (dev split, live LLM, judge model different from generator):
    LLM_BASE_URL=http://localhost:11434/v1 python eval/run_answer_eval.py --split dev --tag v1.1-dev
Per-question results are appended to eval/results/answers-<tag>.jsonl (resumable); the summary is printed and saved to
eval/results/answers-<tag>.summary.json. Use --mode extractive for the no-LLM baseline and --no-judge to skip the judge.
"""
import argparse
import datetime
import json
import os
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app import ingest, qa  # noqa: E402
from app.config import settings  # noqa: E402
from app.retriever import Retriever  # noqa: E402
from eval import judge  # noqa: E402
from eval import metrics as M  # noqa: E402
from eval.run_retrieval_eval import dataset_sha  # noqa: E402
from eval.validate_dataset import load  # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), "results")


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def run_question(retriever, row, use_llm, judge_model):
    out = {"id": row["id"], "category": row["category"], "answerable": row["answerable"], "question": row["question"]}
    try:
        res = qa.answer(retriever, row["question"], use_llm=use_llm)
    except Exception as e:  # LLMError etc.: recorded, never silently dropped
        out["error"] = f"{type(e).__name__}: {e}"
        return out
    hits = retriever.search(row["question"], k=settings.top_k, mode=settings.retrieval_mode)
    retrieved = [c.section_id for c in res.citations]
    cited = [c.section_id for c in res.citations if c.cited] if use_llm else retrieved[:1]
    out.update(refused=res.refused, refusal_reason=res.refusal_reason, answer=res.answer, confidence=res.confidence,
               retrieved=retrieved, cited=cited, latency_ms=res.latency_ms)
    gold = row["gold_sections"]
    if row["answerable"] and gold and not res.refused:
        p, r = M.citation_precision_recall(cited, gold)
        if row["gold_mode"] == "any":
            r = 1.0 if set(cited) & set(gold) else 0.0
        out.update(citation_precision=p, citation_recall=r)
    if judge_model and not res.refused and res.answer:
        out["faithfulness"] = judge.faithfulness(row["question"], hits, res.answer, judge_model)
        out["relevance"] = judge.relevance(row["question"], res.answer, judge_model, reference=row["gold_answer"])
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 4) if xs else None


def summarise(rows):
    ok = [r for r in rows if "error" not in r]
    scored = [r for r in ok if r["category"] != "ambiguous"]
    s = {"n_total": len(rows), "n_errors": len(rows) - len(ok), "n_scored": len(scored)}
    s["refusal"] = M.refusal_confusion([(r["answerable"], r["refused"]) for r in scored])
    s["refusal_by_category"] = {}
    for c in sorted({r["category"] for r in ok}):
        cr = [r for r in ok if r["category"] == c]
        s["refusal_by_category"][c] = {"n": len(cr), "refused_share": round(sum(r["refused"] for r in cr) / len(cr), 3)}
    answered = [r for r in scored if r["answerable"] and not r["refused"]]
    s["citation_precision"] = mean([r.get("citation_precision") for r in answered])
    s["citation_recall"] = mean([r.get("citation_recall") for r in answered])
    s["faithfulness"] = mean([r.get("faithfulness", {}).get("score") for r in ok])
    fs = [r["faithfulness"]["score"] for r in ok if r.get("faithfulness", {}).get("score") is not None]
    s["fully_faithful_share"] = round(sum(f == 1.0 for f in fs) / len(fs), 3) if fs else None
    s["relevance"] = mean([r.get("relevance", {}).get("score") for r in answered])
    s["judge_unscored"] = sum(1 for r in ok if "faithfulness" in r and r["faithfulness"]["score"] is None)
    lat = [r["latency_ms"] for r in ok if r.get("latency_ms") is not None]
    s["latency_ms"] = {"p50": M.percentile(lat, 50), "p95": M.percentile(lat, 95)}
    s["unanswerable_answered_ids"] = [r["id"] for r in scored if not r["answerable"] and not r["refused"]]
    s["false_refusal_ids"] = [r["id"] for r in scored if r["answerable"] and r["refused"]]
    amb = [r for r in ok if r["category"] == "ambiguous"]
    s["ambiguous"] = {"n": len(amb), "refused": sum(r["refused"] for r in amb),
                      "low_confidence": sum(r.get("confidence") == "low" for r in amb)}
    return s


def print_summary(s):
    r = s["refusal"]
    print(f"\nquestions: {s['n_total']} (errors: {s['n_errors']}, scored excl. ambiguous: {s['n_scored']})")
    print(f"refusal accuracy        {r['accuracy']:.3f}   false refusals {r['false_refusal']} "
          f"({r['false_refusal_rate']:.3f})   unanswerable answered {r['should_have_refused']} "
          f"({r['unanswerable_answered_rate']:.3f})")
    print(f"citation precision      {s['citation_precision']}    citation recall {s['citation_recall']}")
    print(f"faithfulness            {s['faithfulness']}    fully faithful answers {s['fully_faithful_share']}"
          f"    (judge unscored: {s['judge_unscored']})")
    print(f"answer relevance        {s['relevance']}")
    print(f"latency ms p50/p95      {s['latency_ms']['p50']:.0f}/{s['latency_ms']['p95']:.0f}")
    print("refused share by category:", {c: v["refused_share"] for c, v in s["refusal_by_category"].items()})
    print("unanswerable questions that were answered:", s["unanswerable_answered_ids"])
    print("answerable questions that were refused:   ", s["false_refusal_ids"])
    print("ambiguous:", s["ambiguous"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--mode", default="llm", choices=["llm", "extractive"])
    ap.add_argument("--judge-model", default="qwen2.5:14b")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tag")
    ap.add_argument("--llm-base-url")
    args = ap.parse_args()

    use_llm = args.mode == "llm"
    if use_llm:
        settings.llm_base_url = args.llm_base_url or settings.llm_base_url or "http://localhost:11434/v1"
    judge_model = None if args.no_judge else args.judge_model
    if use_llm and judge_model == settings.llm_model:
        print("WARNING: judge model equals generator model (self-preference bias)")
    rows = load("dev") + load("test") if args.split == "all" else load(args.split)
    rows = rows[: args.limit] if args.limit else rows
    tag = args.tag or f"{args.mode}-{args.split}-{datetime.date.today().isoformat()}"
    path = os.path.join(RESULTS, f"answers-{tag}.jsonl")
    os.makedirs(RESULTS, exist_ok=True)
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            done = {json.loads(line)["id"]: json.loads(line) for line in f}
    retriever = Retriever(ingest.load())
    todo = [r for r in rows if r["id"] not in done]
    print(f"tag={tag} mode={args.mode} generator={settings.llm_model if use_llm else '-'} judge={judge_model} "
          f"to_run={len(todo)} already_done={len(done)}")
    with open(path, "a") as f:
        for i, row in enumerate(todo, 1):
            out = run_question(retriever, row, use_llm, judge_model)
            done[row["id"]] = out
            f.write(json.dumps(out) + "\n")
            f.flush()
            print(f"[{i}/{len(todo)}] id={row['id']} {row['category']:13s} "
                  f"{'ERROR ' + out['error'][:60] if 'error' in out else ('refused' if out['refused'] else 'answered')}",
                  flush=True)
    all_rows = [done[r["id"]] for r in rows if r["id"] in done]
    summary = summarise(all_rows)
    summary["config"] = {"tag": tag, "git_sha": git_sha(), "mode": args.mode, "split": args.split,
                         "dataset_sha256": dataset_sha(args.split), "generator": settings.llm_model if use_llm else None,
                         "judge": judge_model, "prompt_version": settings.prompt_version if use_llm else None,
                         "judge_prompts": [judge.FAITHFULNESS_PROMPT, judge.RELEVANCE_PROMPT],
                         "retrieval_mode": settings.retrieval_mode, "top_k": settings.top_k,
                         "min_retrieval_score": settings.min_retrieval_score,
                         "regulation_version": settings.regulation_version,
                         "date": datetime.date.today().isoformat()}
    print_summary(summary)
    with open(os.path.join(RESULTS, f"answers-{tag}.summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
