"""Helpers shared by the scikit-learn classifiers."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from triage_bench.classifiers.base import Prediction, top3_from_proba


def proba_to_predictions(proba: Any, classes: list[int], elapsed_s: float) -> list[Prediction]:
    """Turn a probability matrix into predictions with amortised per-message latency."""
    n = len(proba)
    per_ms = 1000.0 * elapsed_s / max(n, 1)
    out = []
    for row in np.asarray(proba):
        top3 = top3_from_proba(row.tolist(), classes)
        out.append(
            Prediction(label=top3[0][0], confidence=top3[0][1], top3=top3, latency_ms=per_ms)
        )
    return out


def make_logreg(C: float, seed: int) -> Any:
    """Logistic regression with inverse regularisation strength ``C``.

    scikit-learn 1.10 deprecates ``C`` for ``alpha = 1 / C`` (identical results); older
    versions, resolved on Python 3.11, only accept ``C``.
    """
    import inspect

    from sklearn.linear_model import LogisticRegression

    params = inspect.signature(LogisticRegression).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=1.0 / C, max_iter=3000, random_state=seed)
    return LogisticRegression(C=C, max_iter=3000, random_state=seed)


class Timer:
    def __enter__(self) -> Timer:
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed = time.perf_counter() - self.start
