"""Training and evaluation pipeline.

Layout of outputs (all committed):

- ``results/val/...``   validation results, used for every tuning choice.
- ``results/...``       test results (the one-off final run).
- ``<split dir>/predictions/<model>.csv``  one row per example: the source of every metric.
- ``<split dir>/timing.csv``  wall-clock latency of the local models. This is measured, not
  derived, so ``verify`` reports it but does not require it to match.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from triage_bench.classifiers.base import IntentClassifier, Prediction
from triage_bench.classifiers.embed_lr import EmbedLR
from triage_bench.classifiers.tfidf_lr import TfidfLR
from triage_bench.config import Config
from triage_bench.data import load_banking77
from triage_bench.encoders import get_encoder
from triage_bench.eval.calibration import expected_calibration_error, reliability_bins
from triage_bench.eval.errors import error_analysis_markdown, top_confused_pairs
from triage_bench.eval.metrics import accuracy, cost_per_1000, latency_stats, macro_f1
from triage_bench.eval.stats import bootstrap_ci, mcnemar_all
from triage_bench.splits import Splits, make_splits, stratified_sample

LOCAL_MODELS = ("tfidf_lr", "embed_lr")
TIMING_N = 200
PRED_COLUMNS = ["id", "label", "pred", "confidence", "top3", "latency_ms", "cost_usd", "error"]


def load_splits(cfg: Config) -> Splits:
    train, test = load_banking77(cfg.paths.banking77)
    return make_splits(train, test, float(cfg.get("data.val_fraction")), cfg.seed)


def split_dir(cfg: Config, split: str) -> Path:
    return cfg.results_dir if split == "test" else cfg.results_dir / split


def encoder_for(cfg: Config) -> Any:
    return get_encoder(str(cfg.get("models.embed_lr.encoder")), cfg.paths.embed_cache)


# --------------------------------------------------------------------------- training


def _make_local(name: str, cfg: Config, C: float) -> IntentClassifier:
    if name == "tfidf_lr":
        return TfidfLR(C=C, seed=cfg.seed)
    if name == "embed_lr":
        return EmbedLR(encoder_for(cfg), C=C, seed=cfg.seed)
    raise ValueError(f"not a local model: {name}")


def train_local(
    cfg: Config, names: Sequence[str], log: Callable[[str], None] = print
) -> pd.DataFrame:
    """Tune C on validation for each local model, refit on train with the best C, save it.

    The final model is fit on train only, so validation stays clean for threshold selection.
    """
    splits = load_splits(cfg)
    tr_x, tr_y = splits.train["text"].tolist(), splits.train["label"].tolist()
    va_x, va_y = splits.val["text"].tolist(), splits.val["label"].tolist()
    rows = []
    cfg.paths.models.mkdir(parents=True, exist_ok=True)
    for name in names:
        best: tuple[float, float, IntentClassifier] | None = None
        for C in cfg.get(f"models.{name}.C_grid"):
            clf = _make_local(name, cfg, float(C))
            clf.fit(tr_x, tr_y)
            preds = [p.label for p in clf.predict(va_x)]
            acc, f1 = accuracy(va_y, preds), macro_f1(va_y, preds)
            rows.append({"model": name, "C": float(C), "val_accuracy": acc, "val_macro_f1": f1})
            log(f"  {name} C={C}: val accuracy {acc:.4f}, macro-F1 {f1:.4f}")
            if best is None or acc > best[0]:
                best = (acc, float(C), clf)
        assert best is not None
        log(f"  {name}: chose C={best[1]}")
        joblib.dump({"model": best[2], "C": best[1]}, cfg.paths.models / f"{name}.joblib")
    tuning = pd.DataFrame(rows)
    out = split_dir(cfg, "val")
    out.mkdir(parents=True, exist_ok=True)
    tuning.to_csv(out / "tuning.csv", index=False)
    return tuning


def load_local(cfg: Config, name: str) -> IntentClassifier:
    path = cfg.paths.models / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run `triage-bench train` first.")
    clf: IntentClassifier = joblib.load(path)["model"]
    if isinstance(clf, EmbedLR):
        clf.encoder = encoder_for(cfg)
    return clf


def measure_latency(clf: IntentClassifier, texts: list[str]) -> list[float]:
    """Per-message wall-clock latency, one message at a time, embedding cache off.

    One untimed warm-up call first, so model loading is not counted as latency.
    """
    out: list[float] = []
    if not texts:
        return out
    if isinstance(clf, EmbedLR):
        clf.predict(texts[:1], use_cache=False)
    else:
        clf.predict(texts[:1])
    for t in texts:
        start = time.perf_counter()
        if isinstance(clf, EmbedLR):
            clf.predict([t], use_cache=False)
        else:
            clf.predict([t])
        out.append(1000.0 * (time.perf_counter() - start))
    return out


# --------------------------------------------------------------------------- predictions


def predictions_frame(df: pd.DataFrame, preds: list[Prediction], timed: bool) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": df["id"].to_numpy(),
            "label": df["label"].to_numpy(),
            "pred": [p.label for p in preds],
            "confidence": [round(float(p.confidence), 6) for p in preds],
            "top3": [json.dumps([[int(a), round(float(b), 6)] for a, b in p.top3]) for p in preds],
            "latency_ms": [p.latency_ms if timed else float("nan") for p in preds],
            "cost_usd": [p.cost_usd for p in preds],
            "error": [p.error or "" for p in preds],
        }
    )


def write_predictions(cfg: Config, split: str, model: str, frame: pd.DataFrame) -> Path:
    d = split_dir(cfg, split) / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{model}.csv"
    frame[PRED_COLUMNS].to_csv(path, index=False)
    return path


def read_predictions(cfg: Config, split: str, model: str) -> pd.DataFrame:
    path = split_dir(cfg, split) / "predictions" / f"{model}.csv"
    return pd.read_csv(path, keep_default_na=False, na_values=[""], dtype={"error": str}).fillna(
        {"error": ""}
    )


def predict_local(
    cfg: Config, split: str, names: Sequence[str], log: Callable[[str], None] = print
) -> None:
    splits = load_splits(cfg)
    df = splits.get(split)
    texts = df["text"].tolist()
    timing_rows = []
    for name in names:
        clf = load_local(cfg, name)
        preds = clf.predict(texts)
        write_predictions(cfg, split, name, predictions_frame(df, preds, timed=False))
        lat = measure_latency(clf, texts[:TIMING_N])
        mean, p95 = latency_stats(lat)
        timing_rows.append({"model": name, "n_timed": len(lat), "mean_ms": mean, "p95_ms": p95})
        log(f"  {name}: predicted {len(df)} {split} messages; latency mean {mean:.1f} ms")
    if timing_rows:
        out = split_dir(cfg, split) / "timing.csv"
        old = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["model"])
        old = old[~old["model"].isin(names)]
        merged = pd.concat([old, pd.DataFrame(timing_rows)], ignore_index=True)
        merged["n_timed"] = merged["n_timed"].astype(int)
        merged.sort_values("model").to_csv(out, index=False)


# --------------------------------------------------------------------------- summaries


@dataclass
class ModelResult:
    model: str
    sample: str
    frame: pd.DataFrame  # predictions with text merged in


def llm_sample_ids(cfg: Config, split: str, per_class: int) -> list[str]:
    df = load_splits(cfg).get(split)
    return stratified_sample(df, per_class, cfg.seed)["id"].tolist()


def benchmark_rows(
    results: Sequence[ModelResult], timing: pd.DataFrame, cfg: Config
) -> pd.DataFrame:
    n_boot = int(cfg.get("eval.bootstrap_resamples"))
    bins = int(cfg.get("eval.ece_bins"))
    rows = []
    for r in results:
        f = r.frame
        y, p = f["label"].to_numpy(), f["pred"].to_numpy()
        acc = bootstrap_ci(y, p, accuracy, n_boot, cfg.seed)
        f1 = bootstrap_ci(y, p, macro_f1, n_boot, cfg.seed)
        ece = expected_calibration_error(f["confidence"], y == p, bins)
        lat_mean = lat_p95 = float("nan")
        lat_source = ""
        if f["latency_ms"].notna().all() and len(f):
            lat_mean, lat_p95 = latency_stats(f["latency_ms"].tolist())
            lat_source = "per-call (recorded)"
        elif r.model in set(timing.get("model", [])):
            t = timing[timing["model"] == r.model].iloc[0]
            lat_mean, lat_p95 = float(t["mean_ms"]), float(t["p95_ms"])
            lat_source = f"local CPU, {int(t['n_timed'])} msgs timed"
        rows.append(
            {
                "model": r.model,
                "sample": r.sample,
                "n": len(f),
                "accuracy": acc.point,
                "accuracy_lo": acc.low,
                "accuracy_hi": acc.high,
                "macro_f1": f1.point,
                "macro_f1_lo": f1.low,
                "macro_f1_hi": f1.high,
                "ece": ece,
                "errors": int((f["pred"] < 0).sum()),
                "latency_mean_ms": lat_mean,
                "latency_p95_ms": lat_p95,
                "latency_source": lat_source,
                "cost_per_1000_usd": cost_per_1000(f["cost_usd"].tolist()),
            }
        )
    return pd.DataFrame(rows)


def benchmark_markdown(bench: pd.DataFrame, split: str) -> str:
    def ci(r: pd.Series, k: str) -> str:
        return f"{100 * r[k]:.1f} [{100 * r[k + '_lo']:.1f}, {100 * r[k + '_hi']:.1f}]"

    lines = [
        f"# Benchmark ({split})",
        "",
        "Accuracy and macro-F1 in %, with 95% bootstrap confidence intervals "
        "(1,000 resamples). ECE uses 15 equal-width bins. Cost is the **API-equivalent** "
        "cost per 1,000 messages in USD.",
        "",
    ]
    for sample, group in bench.groupby("sample", sort=False):
        lines += [
            f"## {sample}",
            "",
            "| Model | n | Accuracy | Macro-F1 | ECE | Errors | p95 latency (ms) "
            "| Latency source | Cost / 1k (USD) |",
            "|---|---:|---:|---:|---:|---:|---:|---|---:|",
        ]
        for _, r in group.iterrows():
            lat = "n/a" if np.isnan(r["latency_p95_ms"]) else f"{r['latency_p95_ms']:.1f}"
            lines.append(
                f"| `{r['model']}` | {r['n']} | {ci(r, 'accuracy')} | {ci(r, 'macro_f1')} | "
                f"{r['ece']:.3f} | {r['errors']} | {lat} | {r['latency_source']} | "
                f"{r['cost_per_1000_usd']:.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


def mcnemar_markdown(
    results: Sequence[ModelResult], split: str, sample: str
) -> tuple[str, pd.DataFrame]:
    correct = {r.model: (r.frame["label"] == r.frame["pred"]).to_numpy() for r in results}
    tests = mcnemar_all(correct)
    df = pd.DataFrame([t.__dict__ for t in tests])
    lines = [
        f"# McNemar tests ({split}, {sample})",
        "",
        "Pairwise McNemar tests on the same examples. `A only` = A right and B wrong. "
        "Exact binomial test when discordant pairs < 25, otherwise chi-squared with continuity "
        "correction. p-values are Holm–Bonferroni corrected across all pairs.",
        "",
        "| A | B | A only | B only | p (raw) | p (Holm) | Significant at 0.05 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for t in tests:
        sig = "yes" if t.p_holm < 0.05 else "no"
        lines.append(
            f"| `{t.a}` | `{t.b}` | {t.a_only} | {t.b_only} | "
            f"{t.p_value:.3g} | {t.p_holm:.3g} | {sig} |"
        )
    return "\n".join(lines) + "\n", df


def calibration_frame(results: Sequence[ModelResult], n_bins: int) -> pd.DataFrame:
    rows = []
    for r in results:
        f = r.frame
        for b in reliability_bins(f["confidence"], f["label"] == f["pred"], n_bins):
            rows.append({"model": r.model, "sample": r.sample, **b.__dict__})
    return pd.DataFrame(rows)


def summarise(
    cfg: Config,
    split: str,
    models: Sequence[str],
    llm_models: Sequence[str] = (),
    llm_per_class: int | None = None,
) -> pd.DataFrame:
    """Recompute every metric for ``split`` from the saved prediction files and write reports.

    Non-LLM models are reported on the full split and on the LLM sample, so every comparison
    with an LLM is like-for-like.
    """
    out = split_dir(cfg, split)
    df = load_splits(cfg).get(split)[["id", "text"]]
    timing_path = out / "timing.csv"
    timing = pd.read_csv(timing_path) if timing_path.exists() else pd.DataFrame(columns=["model"])

    loaded = {m: read_predictions(cfg, split, m).merge(df, on="id") for m in models}
    full = [ModelResult(m, f"full {split} set", loaded[m]) for m in models if m not in llm_models]
    results = list(full)
    matched: list[ModelResult] = []
    if llm_models:
        per_class = llm_per_class or int(cfg.get("eval.llm_sample_per_class"))
        ids = set(llm_sample_ids(cfg, split, per_class))
        label = f"matched LLM sample ({len(ids)} messages)"
        for m in models:
            f = loaded[m][loaded[m]["id"].isin(ids)].reset_index(drop=True)
            if len(f) != len(ids):
                raise ValueError(f"{m}: {len(f)} predictions on the {len(ids)}-message LLM sample")
            matched.append(ModelResult(m, label, f))
        results = matched + full

    bench = benchmark_rows(results, timing, cfg)
    bench.to_csv(out / "benchmark.csv", index=False)
    (out / "benchmark.md").write_text(benchmark_markdown(bench, split))

    primary = matched or full
    md, mc = mcnemar_markdown(primary, split, primary[0].sample)
    (out / "mcnemar.md").write_text(md)
    mc.to_csv(out / "mcnemar.csv", index=False)
    calibration_frame(results, int(cfg.get("eval.ece_bins"))).to_csv(
        out / "calibration.csv", index=False
    )

    # Error analysis on the best non-LLM model over the full split (most examples).
    best = (
        max(full, key=lambda r: accuracy(r.frame["label"].to_numpy(), r.frame["pred"].to_numpy()))
        if full
        else primary[0]
    )
    pairs = top_confused_pairs(
        best.frame, int(cfg.get("eval.top_confused_pairs")), int(cfg.get("eval.examples_per_pair"))
    )
    (out / "error_analysis.md").write_text(
        error_analysis_markdown(pairs, best.model, f"{split} ({best.sample})", len(best.frame))
    )
    return bench
