"""Point metrics: accuracy, macro-F1, per-class F1, latency and cost."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import f1_score

from triage_bench.labels import N_CLASSES

IntSeq = Sequence[int] | np.ndarray


def accuracy(y_true: IntSeq, y_pred: IntSeq) -> float:
    t, p = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(t == p)) if len(t) else float("nan")


def macro_f1(y_true: IntSeq, y_pred: IntSeq) -> float:
    """Macro-F1 over the classes present in ``y_true``. Failed predictions (-1) count as wrong."""
    labels = sorted(set(np.asarray(y_true).tolist()))
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def per_class_f1(y_true: IntSeq, y_pred: IntSeq) -> dict[int, float]:
    labels = list(range(N_CLASSES))
    scores = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    present = set(np.asarray(y_true).tolist())
    return {lab: float(s) for lab, s in zip(labels, scores, strict=True) if lab in present}


def latency_stats(latencies_ms: Sequence[float]) -> tuple[float, float]:
    """Mean and 95th-percentile latency in milliseconds."""
    arr = np.asarray(latencies_ms, dtype=float)
    return float(arr.mean()), float(np.percentile(arr, 95))


def cost_per_1000(costs_usd: Sequence[float]) -> float:
    arr = np.asarray(costs_usd, dtype=float)
    return float(1000.0 * arr.mean()) if len(arr) else 0.0
