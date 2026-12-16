"""Metric code checked against hand-computed values and the special cases in VALIDATION.md."""
from solution.evaluate import compute_metrics, f1, percentile


def test_f1_special_cases():
    assert f1([False, False], [False, False]) == 1.0      # no predicted, no gold positives
    assert f1([False, False], [True, False]) == 0.0       # no predicted, some gold positives
    assert f1([True, False], [False, False]) == 0.0       # only false positives


def test_f1_formula():
    # TP=2, FP=1, FN=1 -> 2*2 / (4+1+1) = 0.6667
    assert round(f1([True, True, True, False], [True, True, False, True]), 4) == 0.6667


def _pred(solv, clear, tech, cites, cost):
    return {"solvable_by_ai": {"value": solv}, "clarity": {"is_clear": clear}, "requires_technical_team": tech,
            "citations": [{"id": c} for c in cites], "telemetry": {"cost_usd": cost}}


def _gold(solv, clear, tech, ids):
    return {"solvable_by_ai": solv, "is_clear": clear, "requires_technical_team": tech, "relevant_source_ids": ids}


def test_compute_metrics():
    preds = [_pred(True, True, False, ["T-1"], 0.01), _pred(True, False, True, ["T-9"], 0.02),
             _pred(False, True, False, [], 0.0), _pred(True, True, True, ["MOD-X", "T-3"], 0.03)]
    golds = [_gold(True, True, False, ["T-1", "T-2"]), _gold(True, False, False, ["T-5"]),
             _gold(True, True, False, []), _gold(True, True, True, ["T-3"])]
    m = compute_metrics(preds, golds)
    assert m["solvability_accuracy"] == 0.75
    assert m["clarity_f1"] == 1.0                        # one unclear, found
    assert m["technical_routing_f1"] == 0.6667           # TP=1 FP=1 FN=0
    assert m["citation_hit_rate"] == 0.6667              # 2 of 3 tickets with gold sources
    assert m["avg_cost_usd_per_ticket"] == 0.015


def test_citation_rate_zero_when_no_gold_sources():
    m = compute_metrics([_pred(True, True, False, ["T-1"], 0)], [_gold(True, True, False, [])])
    assert m["citation_hit_rate"] == 0.0


def test_percentile_nearest_rank():
    assert percentile(list(range(1, 21)), 95) == 19
    assert percentile([5.0], 95) == 5.0
