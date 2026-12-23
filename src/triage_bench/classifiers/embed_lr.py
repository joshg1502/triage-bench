"""Sentence embeddings (default BAAI/bge-small-en-v1.5, CPU) with logistic regression."""

from __future__ import annotations

from typing import Any

from triage_bench.classifiers.base import Prediction
from triage_bench.classifiers.sklearn_common import Timer, make_logreg, proba_to_predictions
from triage_bench.encoders import Encoder


class EmbedLR:
    name = "embed_lr"

    def __init__(self, encoder: Encoder, C: float = 10.0, seed: int = 42) -> None:
        self.encoder = encoder
        self.C = C
        self.seed = seed
        self.clf: Any = None

    def fit(self, texts: list[str], labels: list[int]) -> None:
        x = self.encoder.encode(texts)
        self.clf = make_logreg(self.C, self.seed)
        self.clf.fit(x, labels)

    def predict(self, texts: list[str], use_cache: bool = True) -> list[Prediction]:
        if self.clf is None:
            raise RuntimeError("fit() first")
        with Timer() as t:
            x = self.encoder.encode(texts, use_cache=use_cache)
            proba = self.clf.predict_proba(x)
        classes = [int(c) for c in self.clf.classes_]
        return proba_to_predictions(proba, classes, t.elapsed)

    def __getstate__(self) -> dict[str, Any]:
        # The encoder is rebuilt on load; only its name is pickled.
        state = self.__dict__.copy()
        state["encoder"] = None
        state["encoder_name"] = self.encoder.name
        return state
