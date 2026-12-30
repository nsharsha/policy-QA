"""Pure metric functions (no model or network): easy to unit test.

Retrieval: ranks of gold sections -> hit@k, reciprocal rank, nDCG@k (binary relevance), coverage@k.
Generation: citation precision/recall, refusal confusion, mean helpers, bootstrap confidence intervals.
"""
import math
import random
import statistics


def gold_ranks(ranked_ids, gold):
    """1-based rank of each gold section in the ranked list (None when absent)."""
    pos = {s: i + 1 for i, s in enumerate(ranked_ids)}
    return [pos.get(g) for g in gold]


def hit_at_k(ranked_ids, gold, k, mode="any"):
    top = set(ranked_ids[:k])
    return all(g in top for g in gold) if mode == "all" else any(g in top for g in gold)


def coverage_at_k(ranked_ids, gold, k):
    top = set(ranked_ids[:k])
    return sum(g in top for g in gold) / len(gold)


def reciprocal_rank(ranked_ids, gold, mode="any"):
    """'any': rank of the first gold section. 'all': rank at which the LAST gold section appears."""
    ranks = [r for r in gold_ranks(ranked_ids, gold)]
    if mode == "all":
        return 0.0 if any(r is None for r in ranks) else 1.0 / max(ranks)
    found = [r for r in ranks if r is not None]
    return 1.0 / min(found) if found else 0.0


def ndcg_at_k(ranked_ids, gold, k):
    gold = set(gold)
    dcg = sum(1.0 / math.log2(i + 2) for i, s in enumerate(ranked_ids[:k]) if s in gold)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(gold))))
    return dcg / ideal if ideal else 0.0


def bootstrap_ci(values, n=1000, seed=0, alpha=0.05):
    """Percentile bootstrap CI of the mean over per-question values."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(n))
    return (means[int(alpha / 2 * n)], means[int((1 - alpha / 2) * n) - 1])


def percentile(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]


def citation_precision_recall(cited, gold):
    """Precision: share of cited sections that are gold. Recall: share of gold sections that were cited."""
    cited, gold = set(cited), set(gold)
    precision = len(cited & gold) / len(cited) if cited else 0.0
    recall = len(cited & gold) / len(gold) if gold else 0.0
    return precision, recall


def refusal_confusion(rows):
    """rows: iterable of (should_answer: bool, refused: bool). Returns counts and rates."""
    tp = sum(1 for a, r in rows if a and not r)       # answered an answerable question
    fn = sum(1 for a, r in rows if a and r)           # wrongly refused
    tn = sum(1 for a, r in rows if not a and r)       # correctly refused
    fp = sum(1 for a, r in rows if not a and not r)   # answered an unanswerable question (hallucination risk)
    total = tp + fn + tn + fp
    return {"answered_ok": tp, "false_refusal": fn, "correct_refusal": tn, "should_have_refused": fp,
            "accuracy": (tp + tn) / total if total else 0.0,
            "false_refusal_rate": fn / (tp + fn) if tp + fn else 0.0,
            "unanswerable_answered_rate": fp / (tn + fp) if tn + fp else 0.0}


def cohen_kappa(a, b):
    """Cohen's kappa for two equal-length lists of categorical labels."""
    n = len(a)
    if n == 0 or n != len(b):
        raise ValueError("need two non-empty lists of equal length")
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    labels = set(a) | set(b)
    expected = sum((a.count(c) / n) * (b.count(c) / n) for c in labels)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def _ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1  # average rank for ties
        i = j + 1
    return ranks


def spearman(x, y):
    """Spearman rank correlation (Pearson on average ranks)."""
    rx, ry = _ranks(x), _ranks(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0
