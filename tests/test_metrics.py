import math

from eval import metrics as M


def test_hit_and_reciprocal_rank_any():
    ranked = ["a", "b", "c", "d"]
    assert M.hit_at_k(ranked, ["c"], 3) and not M.hit_at_k(ranked, ["d"], 3)
    assert M.reciprocal_rank(ranked, ["c", "b"]) == 0.5       # first gold found at rank 2
    assert M.reciprocal_rank(ranked, ["z"]) == 0.0


def test_all_mode_needs_every_gold_section():
    ranked = ["a", "b", "c"]
    assert M.hit_at_k(ranked, ["a", "c"], 3, "all") and not M.hit_at_k(ranked, ["a", "z"], 3, "all")
    assert M.reciprocal_rank(ranked, ["a", "c"], "all") == 1 / 3   # last gold appears at rank 3
    assert M.coverage_at_k(ranked, ["a", "z"], 3) == 0.5


def test_ndcg_binary_relevance():
    assert M.ndcg_at_k(["g", "x"], ["g"], 5) == 1.0
    expected = (1 / math.log2(3)) / 1.0                        # gold at rank 2, ideal is rank 1
    assert abs(M.ndcg_at_k(["x", "g"], ["g"], 5) - expected) < 1e-9
    assert M.ndcg_at_k(["x", "y"], ["g"], 5) == 0.0


def test_bootstrap_ci_brackets_the_mean_and_is_deterministic():
    vals = [1.0] * 8 + [0.0] * 2
    lo, hi = M.bootstrap_ci(vals)
    assert lo <= 0.8 <= hi and (lo, hi) == M.bootstrap_ci(vals)
    assert M.bootstrap_ci([1.0] * 10) == (1.0, 1.0)


def test_percentile():
    assert M.percentile([1, 2, 3, 4, 5], 50) == 3 and M.percentile([], 95) == 0.0


def test_citation_precision_recall():
    assert M.citation_precision_recall(["a", "b"], ["a", "c"]) == (0.5, 0.5)
    assert M.citation_precision_recall([], ["a"]) == (0.0, 0.0)


def test_refusal_confusion():
    rows = [(True, False), (True, True), (False, True), (False, False), (False, True)]
    r = M.refusal_confusion(rows)
    assert (r["answered_ok"], r["false_refusal"], r["correct_refusal"], r["should_have_refused"]) == (1, 1, 2, 1)
    assert r["accuracy"] == 0.6 and r["false_refusal_rate"] == 0.5
    assert abs(r["unanswerable_answered_rate"] - 1 / 3) < 1e-9


def test_cohen_kappa():
    assert M.cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert abs(M.cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-9          # chance-level agreement
    assert abs(M.cohen_kappa([1, 1, 1, 0], [1, 1, 0, 0]) - 0.5) < 1e-9


def test_spearman_handles_ties_and_direction():
    assert abs(M.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-9
    assert abs(M.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1.0) < 1e-9
    assert abs(M.spearman([1, 2, 2, 3], [1, 2, 2, 3]) - 1.0) < 1e-9
