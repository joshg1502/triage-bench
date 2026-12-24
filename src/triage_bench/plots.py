"""Figures (matplotlib, PNG and SVG). Every figure is drawn from a CSV in ``results/`` so the
numbers behind it can be verified; the images themselves are not compared by ``verify``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from triage_bench.labels import intent_name

PALETTE = {
    "tfidf_lr": "#8c8c8c",
    "embed_lr": "#2a6fdb",
    "llm_zeroshot": "#e8a33d",
    "llm_fewshot_knn": "#c2410c",
    "ensemble_agree": "#15803d",
}
LABELS = {
    "tfidf_lr": "TF-IDF + LR",
    "embed_lr": "Embeddings + LR",
    "llm_zeroshot": "LLM zero-shot",
    "llm_fewshot_knn": "LLM few-shot (kNN)",
    "ensemble_agree": "Ensemble (LLM if embed agrees)",
}

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "svg.hashsalt": "triage-bench",
    }
)


def _save(fig, out: Path, name: str) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.png", out / f"{name}.svg"]
    fig.savefig(paths[0], bbox_inches="tight", metadata={"Software": None})
    fig.savefig(paths[1], bbox_inches="tight", metadata={"Date": None, "Creator": None})
    plt.close(fig)
    return paths


def selective_prediction(curves: pd.DataFrame, target: float, out: Path, title: str) -> list[Path]:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for model, g in curves.groupby("model", sort=False):
        g = g.sort_values("coverage")
        ax.plot(
            100 * g["coverage"],
            100 * g["accuracy"],
            label=LABELS.get(model, model),
            color=PALETTE.get(model),
            lw=1.8,
        )
    ax.axhline(100 * target, color="black", ls="--", lw=1)
    ax.text(2, 100 * target + 0.3, f"target {100 * target:.0f}%", fontsize=9)
    ax.set_xlabel("Coverage: share of messages automated (%)")
    ax.set_ylabel("Accuracy on automated messages (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(max(50, 100 * curves["accuracy"].min() - 2), 100.5)
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    return _save(fig, out, "selective_prediction")


def reliability(calib: pd.DataFrame, out: Path, title: str) -> list[Path]:
    samples = calib["sample"].unique().tolist()
    calib = calib[calib["sample"] == samples[0]]
    models = list(dict.fromkeys(calib["model"]))
    fig, axes = plt.subplots(1, len(models), figsize=(3.0 * len(models), 3.2), squeeze=False)
    for ax, m in zip(axes[0], models, strict=True):
        g = calib[(calib["model"] == m) & (calib["count"] > 0)]
        ax.plot([0, 1], [0, 1], color="black", lw=0.8, ls="--")
        ax.bar(
            (g["low"] + g["high"]) / 2,
            g["accuracy"],
            width=(g["high"] - g["low"]) * 0.9,
            color=PALETTE.get(m, "#555"),
            alpha=0.8,
        )
        ax.set_title(LABELS.get(m, m), fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence")
    axes[0][0].set_ylabel("Accuracy")
    fig.suptitle(f"{title} ({samples[0]})", fontsize=10)
    return _save(fig, out, "reliability")


def confusion_top(pred: pd.DataFrame, out: Path, title: str, k: int = 12) -> list[Path]:
    wrong = pred[(pred["label"] != pred["pred"]) & (pred["pred"] >= 0)]
    counts = pd.concat([wrong["label"], wrong["pred"]]).value_counts()
    top = sorted(counts.index[:k].tolist())
    m = np.zeros((len(top), len(top)), dtype=int)
    idx = {lab: i for i, lab in enumerate(top)}
    for g, p in zip(pred["label"], pred["pred"], strict=True):
        if g in idx and p in idx and g != p:
            m[idx[g], idx[p]] += 1
    names = [intent_name(int(t)) for t in top]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(m, cmap="Oranges")
    ax.set_xticks(range(len(top)), names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(top)), names, fontsize=8)
    for i in range(len(top)):
        for j in range(len(top)):
            if m[i, j]:
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=7)
    ax.set_xlabel("Predicted intent")
    ax.set_ylabel("True intent")
    ax.set_title(title)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.7)
    return _save(fig, out, "confusion_top")


def cost_vs_accuracy(bench: pd.DataFrame, out: Path, title: str) -> list[Path]:
    sample = bench["sample"].iloc[0]
    b = bench[bench["sample"] == sample]
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for _, r in b.iterrows():
        x = max(r["cost_per_1000_usd"], 1e-3)
        y = 100 * r["accuracy"]
        err = [[y - 100 * r["accuracy_lo"]], [100 * r["accuracy_hi"] - y]]
        ax.errorbar(x, y, yerr=err, fmt="o", color=PALETTE.get(r["model"]), capsize=3, ms=7)
        ax.annotate(
            LABELS.get(r["model"], r["model"]),
            (x, y),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )
    ax.set_xscale("log")
    ax.set_xlabel("API-equivalent cost per 1,000 messages (USD, log; local models at 0.001)")
    ax.set_ylabel("Accuracy (%) with 95% CI")
    ax.set_title(f"{title}\n{sample}", fontsize=10)
    return _save(fig, out, "cost_vs_accuracy")


def make_all(split_dir: Path, figures_dir: Path, split: str, target: float) -> list[Path]:
    paths: list[Path] = []
    val_dir = split_dir if split == "val" else split_dir / "val"
    curves = val_dir / "selective_curves.csv"
    if curves.exists():
        paths += selective_prediction(
            pd.read_csv(curves), target, figures_dir, "Selective prediction (validation)"
        )
    calib = split_dir / "calibration.csv"
    if calib.exists():
        paths += reliability(pd.read_csv(calib), figures_dir, f"Reliability ({split})")
    bench_p = split_dir / "benchmark.csv"
    if bench_p.exists():
        bench = pd.read_csv(bench_p)
        paths += cost_vs_accuracy(bench, figures_dir, f"Cost against accuracy ({split})")
        best = bench[~bench["model"].str.startswith("llm_")].sort_values("accuracy").iloc[-1]
        pred = pd.read_csv(split_dir / "predictions" / f"{best['model']}.csv")
        paths += confusion_top(
            pred, figures_dir, f"Most-confused intents: {best['model']} ({split})"
        )
    meta = {"split": split, "files": sorted(p.name for p in paths)}
    figures_dir.mkdir(parents=True, exist_ok=True)
    (figures_dir / "index.json").write_text(json.dumps(meta, indent=2) + "\n")
    return paths
