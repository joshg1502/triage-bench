from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from triage_bench.eval.calibration import expected_calibration_error, reliability_bins
from triage_bench.eval.errors import error_analysis_markdown, top_confused_pairs
from triage_bench.eval.metrics import (
    accuracy,
    cost_per_1000,
    latency_stats,
    macro_f1,
    per_class_f1,
)
from triage_bench.eval.stats import CI, bootstrap_ci, mcnemar_all, mcnemar_pair


def test_point_metrics() -> None:
    y = [0, 0, 1, 1]
    p = [0, 1, 1, 1]
    assert accuracy(y, p) == 0.75
    # class 0: P=1 R=.5 F1=.667; class 1: P=.667 R=1 F1=.8
    assert macro_f1(y, p) == pytest.approx((2 / 3 + 0.8) / 2)
    assert per_class_f1(y, p) == pytest.approx({0: 2 / 3, 1: 0.8})
    # A failed prediction (-1) counts as wrong and does not add a class.
    assert macro_f1([0, 1], [0, -1]) == pytest.approx((1.0 + 0.0) / 2)
    assert np.isnan(accuracy([], []))


def test_latency_and_cost() -> None:
    mean, p95 = latency_stats([1.0] * 95 + [100.0] * 5)
    assert mean == pytest.approx(5.95)
    assert 1.0 <= p95 <= 100.0
    assert cost_per_1000([0.001, 0.003]) == pytest.approx(2.0)
    assert cost_per_1000([]) == 0.0


def test_bootstrap_ci_covers_true_accuracy() -> None:
    """On synthetic data with known accuracy 0.8, ~95% of intervals should contain 0.8."""
    rng = np.random.default_rng(0)
    covered = 0
    trials = 200
    for t in range(trials):
        y = np.zeros(400, dtype=int)
        p = np.where(rng.random(400) < 0.8, 0, 1)
        ci = bootstrap_ci(y, p, accuracy, n_resamples=300, seed=t)
        covered += ci.low <= 0.8 <= ci.high
    assert 0.90 <= covered / trials <= 0.99


def test_bootstrap_ci_deterministic_and_formats() -> None:
    y = np.array([0, 1, 1, 0, 1])
    p = np.array([0, 1, 0, 0, 1])
    a = bootstrap_ci(y, p, accuracy, 200, 42)
    assert a == bootstrap_ci(y, p, accuracy, 200, 42)
    assert a.point == 0.8 and a.low <= a.point <= a.high
    assert CI(0.9, 0.85, 0.95).fmt() == "90.0 [85.0, 95.0]"


def test_ece_known_values() -> None:
    # Perfectly calibrated: confidence 1.0 and always right.
    assert expected_calibration_error([1.0, 1.0], [1, 1]) == 0.0
    # Always 0.9 confident, right half the time: ECE = |0.5 - 0.9| = 0.4.
    assert expected_calibration_error([0.9] * 4, [1, 0, 1, 0]) == pytest.approx(0.4)
    # Two bins with 2 bins total: (0.2 conf, acc 0) and (0.8 conf, acc 1), equal weight.
    ece = expected_calibration_error([0.2, 0.2, 0.8, 0.8], [0, 0, 1, 1], n_bins=2)
    assert ece == pytest.approx(0.5 * 0.2 + 0.5 * 0.2)
    assert np.isnan(expected_calibration_error([], []))


def test_reliability_bins_edges() -> None:
    bins = reliability_bins([0.0, 1.0, 0.5], [1, 1, 0], n_bins=2)
    assert [b.count for b in bins] == [2, 1]  # 0.0 and 0.5 in the first bin (0, 0.5]
    assert bins[1].accuracy == 1.0


def test_mcnemar_pair_and_holm() -> None:
    a = np.array([True] * 30 + [False] * 5 + [True] * 50)
    b = np.array([False] * 30 + [True] * 5 + [True] * 50)
    a_only, b_only, _, p, exact = mcnemar_pair(a, b)
    assert (a_only, b_only, exact) == (30, 5, False)
    assert p < 0.001
    same = mcnemar_pair(a, a)
    assert same[3] == 1.0 and same[4] is True
    with pytest.raises(ValueError):
        mcnemar_pair(a, a[:3])

    results = mcnemar_all({"x": a, "y": b, "z": a})
    assert len(results) == 3
    for r in results:
        assert r.p_holm >= r.p_value
    assert mcnemar_all({"only": a}) == []


def test_error_analysis() -> None:
    df = pd.DataFrame(
        {
            "text": ["a", "b", "c", "d", "e"],
            "label": [11, 11, 12, 12, 0],
            "pred": [12, 12, 11, 12, -1],
        }
    )
    pairs = top_confused_pairs(df, k=5, examples=1)
    assert pairs[0] == ("card_arrival", "card_delivery_estimate", 2, ["a"])
    assert len(pairs) == 2  # failures (-1) are not a confusion pair
    md = error_analysis_markdown(pairs, "m", "val", 5)
    assert "`card_arrival` → `card_delivery_estimate` (2)" in md
