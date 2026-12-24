"""k-nearest-neighbour retrieval over the training split, for dynamic few-shot prompts."""

from __future__ import annotations

import numpy as np

from triage_bench.encoders import Encoder


class KNNRetriever:
    """Cosine similarity over L2-normalised embeddings. The pool is fixed at construction:
    the pipeline only ever builds it from the train split, so validation and test messages
    can never appear as examples."""

    def __init__(self, encoder: Encoder, texts: list[str], labels: list[int], ids: list[str]):
        self.encoder = encoder
        self.texts = texts
        self.labels = labels
        self.ids = ids
        self.matrix = encoder.encode(texts)

    def retrieve(self, queries: list[str], k: int) -> list[list[tuple[str, int, str]]]:
        q = self.encoder.encode(queries)
        sims = q @ self.matrix.T
        out = []
        for row in sims:
            top = np.argsort(-row, kind="stable")[:k]
            out.append([(self.texts[i], self.labels[i], self.ids[i]) for i in top])
        return out
