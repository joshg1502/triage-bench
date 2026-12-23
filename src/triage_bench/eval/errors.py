"""Error analysis: the most-confused intent pairs, with example messages."""

from __future__ import annotations

from collections import Counter

import pandas as pd

from triage_bench.labels import intent_name


def top_confused_pairs(
    df: pd.DataFrame, k: int = 15, examples: int = 3
) -> list[tuple[str, str, int, list[str]]]:
    """``df`` has columns text, label, pred. Pairs are (gold, predicted), most frequent first.

    Ties are broken by intent names so the output is deterministic.
    """
    wrong = df[(df["label"] != df["pred"]) & (df["pred"] >= 0)]
    counts = Counter(zip(wrong["label"], wrong["pred"], strict=True))
    ranked = sorted(
        counts.items(), key=lambda kv: (-kv[1], intent_name(kv[0][0]), intent_name(kv[0][1]))
    )
    out = []
    for (gold, pred), n in ranked[:k]:
        texts = wrong[(wrong["label"] == gold) & (wrong["pred"] == pred)]["text"].head(examples)
        out.append((intent_name(int(gold)), intent_name(int(pred)), int(n), texts.tolist()))
    return out


def error_analysis_markdown(
    pairs: list[tuple[str, str, int, list[str]]], model: str, split: str, n_total: int
) -> str:
    lines = [
        f"# Error analysis: `{model}` on {split}",
        "",
        f"The {len(pairs)} most frequent (gold → predicted) confusions out of {n_total} messages.",
        "",
    ]
    for i, (gold, pred, n, texts) in enumerate(pairs, 1):
        lines.append(f"## {i}. `{gold}` → `{pred}` ({n})")
        lines.append("")
        lines.extend(f'- "{t}"' for t in texts)
        lines.append("")
    return "\n".join(lines)
