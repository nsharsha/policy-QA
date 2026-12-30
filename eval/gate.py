"""Regression gate: compare an answer-eval summary against eval/thresholds.json.

Usage: python eval/gate.py eval/results/answers-<tag>.summary.json
Exit code 0 = all thresholds met, 1 = at least one metric regressed.
"""
import json
import sys
from pathlib import Path

THRESHOLDS = Path(__file__).with_name("thresholds.json")

# metric name -> path inside the summary JSON
PATHS = {
    "refusal_accuracy": ("refusal", "accuracy"),
    "false_refusal_rate": ("refusal", "false_refusal_rate"),
    "unanswerable_answered_rate": ("refusal", "unanswerable_answered_rate"),
    "citation_precision": ("citation_precision",),
    "citation_recall": ("citation_recall",),
    "faithfulness": ("faithfulness",),
    "relevance": ("relevance",),
    "latency_p95_ms": ("latency_ms", "p95"),
}


def _get(summary: dict, path: tuple):
    for key in path:
        summary = summary[key]
    return summary


def check(summary: dict, thresholds: dict) -> list[str]:
    """Return a list of human-readable failures (empty = pass)."""
    failures = []
    for name, bounds in thresholds.items():
        value = _get(summary, PATHS[name])
        if "min" in bounds and value < bounds["min"]:
            failures.append(f"{name} = {value:.4f} is below min {bounds['min']}")
        if "max" in bounds and value > bounds["max"]:
            failures.append(f"{name} = {value:.4f} is above max {bounds['max']}")
    return failures


def main() -> int:
    summary = json.loads(Path(sys.argv[1]).read_text())
    failures = check(summary, json.loads(THRESHOLDS.read_text()))
    for f in failures:
        print("FAIL:", f)
    print("gate:", "FAILED" if failures else "passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
