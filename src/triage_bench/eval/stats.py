"""Bootstrap confidence intervals and pairwise McNemar tests with Holm-Bonferroni correction."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

from triage_bench.eval.metrics import IntSeq

Metric = Callable[[np.ndarray, np.ndarray], float]


@dataclass(frozen=True)
class CI:
    point: float
    low: float
    high: float

    def fmt(self, scale: float = 100.0, digits: int = 1) -> str:
        return (
            f"{self.point * scale:.{digits}f} "
            f"[{self.low * scale:.{digits}f}, {self.high * scale:.{digits}f}]"
        )


def bootstrap_ci(
    y_true: IntSeq,
    y_pred: IntSeq,
    metric: Metric,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> CI:
    """Percentile bootstrap: resample examples with replacement, recompute the metric."""
    t, p = np.asarray(y_true), np.asarray(y_pred)
    n = len(t)
    rng = np.random.default_rng(seed)
    stats = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        stats[i] = metric(t[idx], p[idx])
    low, high = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return CI(point=metric(t, p), low=float(low), high=float(high))


@dataclass(frozen=True)
class McNemarResult:
    a: str
    b: str
    a_only: int  # a right, b wrong
    b_only: int  # b right, a wrong
    statistic: float
    p_value: float
    p_holm: float
    exact: bool


def mcnemar_pair(
    correct_a: np.ndarray, correct_b: np.ndarray
) -> tuple[int, int, float, float, bool]:
    """McNemar's test on paired correctness. Exact binomial when discordant pairs < 25."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("McNemar needs predictions on the same examples")
    a_only = int(np.sum(a & ~b))
    b_only = int(np.sum(~a & b))
    table = [[int(np.sum(a & b)), a_only], [b_only, int(np.sum(~a & ~b))]]
    exact = (a_only + b_only) < 25
    res = mcnemar(table, exact=exact, correction=True)
    return a_only, b_only, float(res.statistic), float(res.pvalue), exact


def mcnemar_all(correct: Mapping[str, np.ndarray]) -> list[McNemarResult]:
    """Every pair of classifiers, Holm-Bonferroni corrected across all pairs."""
    pairs = list(combinations(correct, 2))
    raw = [mcnemar_pair(correct[a], correct[b]) for a, b in pairs]
    if not raw:
        return []
    _, p_holm, _, _ = multipletests([r[3] for r in raw], method="holm")
    return [
        McNemarResult(a, b, r[0], r[1], r[2], r[3], float(ph), r[4])
        for (a, b), r, ph in zip(pairs, raw, p_holm, strict=True)
    ]
