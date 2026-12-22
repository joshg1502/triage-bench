"""Train / validation / test splits.

- Validation is a stratified 10% of the official train split (seed 42). All tuning uses it.
- Test is the official test split, untouched. It is used once, for final numbers.
- Train rows whose normalised text also appears in test are dropped (7 rows in the real
  data; see docs/DECISIONS.md), so no test text leaks into train or validation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


@dataclass(frozen=True)
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    dropped_overlap: int

    def get(self, name: str) -> pd.DataFrame:
        if name not in ("train", "val", "test"):
            raise ValueError(f"unknown split {name!r}")
        frame: pd.DataFrame = getattr(self, name)
        return frame


def make_splits(
    train_raw: pd.DataFrame, test_raw: pd.DataFrame, val_fraction: float, seed: int
) -> Splits:
    """Build the three splits. Each frame gets a stable ``id`` column (e.g. ``train-17``)."""
    train = train_raw.copy()
    train["id"] = [f"train-{i}" for i in range(len(train))]
    test = test_raw.copy()
    test["id"] = [f"test-{i}" for i in range(len(test))]

    test_norm = set(test["text"].map(normalise))
    overlap = train["text"].map(normalise).isin(test_norm)
    train = train[~overlap]

    rng = np.random.default_rng(seed)
    val_idx: list[int] = []
    for label in sorted(train["label"].unique()):
        idx = train.index[train["label"] == label].to_numpy()
        idx = rng.permutation(idx)
        n_val = max(1, round(val_fraction * len(idx))) if len(idx) > 1 else 0
        val_idx.extend(idx[:n_val].tolist())
    val_mask = train.index.isin(val_idx)
    cols = ["id", "text", "label"]
    return Splits(
        train=train[~val_mask][cols].reset_index(drop=True),
        val=train[val_mask][cols].reset_index(drop=True),
        test=test[cols].reset_index(drop=True),
        dropped_overlap=int(overlap.sum()),
    )


def stratified_sample(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """Take up to ``per_class`` rows of each label, deterministically, keeping original order."""
    rng = np.random.default_rng(seed)
    keep: list[int] = []
    for label in sorted(df["label"].unique()):
        idx = df.index[df["label"] == label].to_numpy()
        take = min(per_class, len(idx))
        keep.extend(rng.choice(idx, size=take, replace=False).tolist())
    return df.loc[sorted(keep)].reset_index(drop=True)
