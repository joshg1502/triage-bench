"""TF-IDF (word 1-2 grams plus char 3-5 grams) with logistic regression."""

from __future__ import annotations

from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline

from triage_bench.classifiers.base import Prediction
from triage_bench.classifiers.sklearn_common import Timer, make_logreg, proba_to_predictions


class TfidfLR:
    name = "tfidf_lr"

    def __init__(self, C: float = 10.0, seed: int = 42) -> None:
        self.C = C
        self.seed = seed
        self.pipeline: Any = None

    def fit(self, texts: list[str], labels: list[int]) -> None:
        features = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
                (
                    "char",
                    TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
                ),
            ]
        )
        clf = make_logreg(self.C, self.seed)
        self.pipeline = Pipeline([("features", features), ("lr", clf)])
        self.pipeline.fit(texts, labels)

    def predict(self, texts: list[str]) -> list[Prediction]:
        if self.pipeline is None:
            raise RuntimeError("fit() first")
        with Timer() as t:
            proba = self.pipeline.predict_proba(texts)
        classes = [int(c) for c in self.pipeline.classes_]
        return proba_to_predictions(proba, classes, t.elapsed)
