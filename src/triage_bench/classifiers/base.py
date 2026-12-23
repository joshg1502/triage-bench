"""Shared classifier interface and prediction record."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class Prediction:
    """One prediction. ``label`` is -1 when the classifier failed (counted as an error)."""

    label: int
    confidence: float
    top3: list[tuple[int, float]]
    latency_ms: float
    cost_usd: float = 0.0
    error: str | None = None
    extra: dict[str, object] = field(default_factory=dict)


@runtime_checkable
class IntentClassifier(Protocol):
    name: str

    def fit(self, texts: list[str], labels: list[int]) -> None: ...

    def predict(self, texts: list[str]) -> list[Prediction]: ...


def top3_from_proba(row: list[float], classes: list[int]) -> list[tuple[int, float]]:
    order = sorted(range(len(row)), key=lambda i: -row[i])[:3]
    return [(classes[i], float(row[i])) for i in order]
