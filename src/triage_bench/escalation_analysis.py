"""Run the escalation analysis from saved prediction files and write ``escalation.md``.

Thresholds are chosen on validation. If test predictions exist, their consequences are
reported on test (the matched LLM sample, so every policy is compared on the same messages).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from triage_bench.config import Config
from triage_bench.escalation import NEVER, apply_threshold, choose_threshold, selective_curve
from triage_bench.labels import INTENT_TO_ID
from triage_bench.pipeline import ALL_MODELS, llm_sample_ids, read_predictions, split_dir

ENSEMBLE = "ensemble_agree"


def available_models(cfg: Config, split: str) -> list[str]:
    d = split_dir(cfg, split) / "predictions"
    return [m for m in ALL_MODELS if (d / f"{m}.csv").exists()]


def _frames(cfg: Config, split: str) -> dict[str, pd.DataFrame]:
    frames = {m: read_predictions(cfg, split, m) for m in available_models(cfg, split)}
    # Optional ensemble: take the few-shot LLM's label when embed_lr agrees, else escalate.
    if "llm_fewshot_knn" in frames and "embed_lr" in frames:
        fs = frames["llm_fewshot_knn"]
        emb = frames["embed_lr"].set_index("id").loc[fs["id"]]
        agree = fs["pred"].to_numpy() == emb["pred"].to_numpy()
        ens = fs.copy()
        ens["confidence"] = np.where(agree, fs["confidence"].to_numpy(), 0.0)
        ens["cost_usd"] = fs["cost_usd"]
        frames[ENSEMBLE] = ens
    return frames


def _outcome_row(name: str, f: pd.DataFrame, thr: float, forced: np.ndarray) -> dict[str, Any]:
    correct = (f["label"] == f["pred"]).to_numpy()
    out: dict[str, Any] = {"model": name, "n": len(f), "threshold": thr}
    for tag, o in (
        ("", apply_threshold(f["confidence"], correct, thr)),
        ("_rules", apply_threshold(f["confidence"], correct, thr, forced)),
    ):
        out[f"coverage{tag}"] = o.coverage
        out[f"accuracy_automated{tag}"] = o.accuracy_automated
        p = o.per_10k()
        out[f"automated_per_10k{tag}"] = p["automated"]
        out[f"misrouted_per_10k{tag}"] = p["misrouted"]
        out[f"to_agents_per_10k{tag}"] = p["to_agents"]
    return out


def run_escalation(
    cfg: Config, target: float | None = None, log: Callable[[str], None] = print
) -> dict[str, Any]:
    target = float(target if target is not None else cfg.get("escalation.target_accuracy"))
    always_ids = {INTENT_TO_ID[i] for i in cfg.always_human}
    val = _frames(cfg, "val")
    if not val:
        raise FileNotFoundError("No validation predictions. Run `triage-bench evaluate` first.")

    curves, val_rows, thresholds = [], [], {}
    for name, f in val.items():
        correct = (f["label"] == f["pred"]).to_numpy()
        c = selective_curve(f["confidence"], correct)
        c.insert(0, "model", name)
        curves.append(c)
        thr = choose_threshold(f["confidence"], correct, target)
        thresholds[name] = thr
        forced = f["pred"].isin(always_ids).to_numpy()
        val_rows.append(_outcome_row(name, f, thr, forced))
    val_out = pd.DataFrame(val_rows)
    vdir = split_dir(cfg, "val")
    pd.concat(curves, ignore_index=True).to_csv(vdir / "selective_curves.csv", index=False)
    val_out.to_csv(vdir / "escalation.csv", index=False)
    (vdir / "thresholds.json").write_text(
        json.dumps({"target_accuracy": target, "thresholds": thresholds}, indent=2, sort_keys=True)
        + "\n"
    )

    # Recommended policy: the cheapest policy whose validation coverage is within
    # ``coverage_tolerance`` of the best (fixed before the test run; DECISIONS.md D13).
    tol = float(cfg.get("escalation.coverage_tolerance", 0.0))
    cost = {m: float(f["cost_usd"].mean()) for m, f in val.items()}
    best_cov = max(r["coverage"] for r in val_rows)
    close = [r for r in val_rows if r["coverage"] >= best_cov - tol - 1e-12]
    ranked = sorted(close, key=lambda r: (cost[r["model"]], -r["coverage"], r["model"]))
    recommended = ranked[0]["model"]

    test = _frames(cfg, "test")
    test_out = None
    sample_label = ""
    if test:
        per_class = int(cfg.get("eval.llm_sample_per_class"))
        has_llm = any(m.startswith("llm_") or m == ENSEMBLE for m in test)
        ids = set(llm_sample_ids(cfg, "test", per_class)) if has_llm else None
        rows = []
        for name, f in test.items():
            if name not in thresholds:
                continue
            g = f[f["id"].isin(ids)].reset_index(drop=True) if ids is not None else f
            rows.append(
                _outcome_row(name, g, thresholds[name], g["pred"].isin(always_ids).to_numpy())
            )
        test_out = pd.DataFrame(rows)
        test_out.to_csv(cfg.results_dir / "escalation.csv", index=False)
        sample_label = (
            f"matched LLM test sample ({len(ids)} messages)" if ids is not None else "full test set"
        )

    md = escalation_markdown(
        target, val_out, test_out, recommended, sample_label, cfg.always_human, tol
    )
    path = (cfg.results_dir if test_out is not None else vdir) / "escalation.md"
    path.write_text(md)
    rec = {
        "policy": recommended,
        "threshold": thresholds[recommended],
        "target_accuracy": target,
        "coverage_tolerance": tol,
        "rule": "cheapest policy within the tolerance of the best validation coverage",
    }
    (path.parent / "recommendation.json").write_text(
        json.dumps(rec, indent=2, sort_keys=True) + "\n"
    )
    log(f"Recommended policy: {recommended} at threshold {thresholds[recommended]:.3f}")
    log(f"Wrote {path}")
    return {"target": target, "thresholds": thresholds, "recommended": recommended}


def _fmt_thr(t: float) -> str:
    return "none met" if t == NEVER else f"{t:.3f}"


def _table(df: pd.DataFrame, rules: bool) -> list[str]:
    tag = "_rules" if rules else ""
    lines = [
        "| Policy | n | Threshold | Coverage | Accuracy on automated | Automated / 10k "
        "| Misrouted / 10k | To agents / 10k |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        acc = r[f"accuracy_automated{tag}"]
        acc_s = "n/a" if acc != acc else f"{100 * acc:.1f}%"
        lines.append(
            f"| `{r['model']}` | {r['n']} | {_fmt_thr(r['threshold'])} | "
            f"{100 * r[f'coverage{tag}']:.1f}% | {acc_s} | {r[f'automated_per_10k{tag}']:,.0f} | "
            f"{r[f'misrouted_per_10k{tag}']:,.0f} | {r[f'to_agents_per_10k{tag}']:,.0f} |"
        )
    return lines


def escalation_markdown(
    target: float,
    val: pd.DataFrame,
    test: pd.DataFrame | None,
    recommended: str,
    sample_label: str,
    always_human: list[str],
    tolerance: float = 0.0,
) -> str:
    rec_val = val[val["model"] == recommended].iloc[0]
    best_model = str(val.sort_values("coverage", ascending=False)["model"].iloc[0])
    lines = [
        "# Escalation policy",
        "",
        f"Target: at least **{100 * target:.0f}% accuracy on automated messages**. For each policy "
        "the confidence threshold that automates the most messages while meeting the target was "
        "chosen on the validation set. A message is *misrouted* when it is automated with the "
        "wrong intent. `ensemble_agree` uses the few-shot LLM's label only when `embed_lr` agrees "
        "with it, and escalates otherwise.",
        "",
        f"**Recommended policy: `{recommended}` with threshold {_fmt_thr(rec_val['threshold'])}**: "
        f"the cheapest policy whose validation coverage at the target is within "
        f"{100 * tolerance:.0f} point(s) of the best "
        f"({100 * val['coverage'].max():.1f}%, `{best_model}`). "
        "This rule was fixed before the test run.",
        "",
    ]
    if test is not None and recommended in set(test["model"]):
        t = test[test["model"] == recommended].iloc[0]
        lines += [
            f"On the test set ({sample_label}), out of 10,000 messages it would:",
            "",
            f"- automate **{t['automated_per_10k']:,.0f}** ({100 * t['coverage']:.1f}%), with "
            f"{100 * t['accuracy_automated']:.1f}% of those routed correctly;",
            f"- misroute **{t['misrouted_per_10k']:,.0f}**;",
            f"- send **{t['to_agents_per_10k']:,.0f}** to agents.",
            "",
            "With the always-human rule applied as well, it would automate "
            f"{t['automated_per_10k_rules']:,.0f}, misroute {t['misrouted_per_10k_rules']:,.0f} "
            f"and send {t['to_agents_per_10k_rules']:,.0f} to agents.",
            "",
        ]
        if t["accuracy_automated"] < target:
            lines += [
                f"Accuracy on automated messages fell below the {100 * target:.0f}% target on "
                "test. A threshold chosen to just meet a target on validation is optimistic, "
                "because it is fitted to that sample.",
                "",
            ]
    else:
        lines += [
            "These are validation (in-sample) figures: the thresholds were chosen on this data, "
            "so they flatter the policy. Test-set consequences are added after the one-off test "
            "run.",
            "",
        ]
    if test is not None:
        lines += [f"## Test ({sample_label}), threshold only", "", *_table(test, False), ""]
        lines += [
            f"## Test ({sample_label}), threshold plus always-human rule",
            "",
            *_table(test, True),
            "",
        ]
    lines += ["## Validation (thresholds chosen here), threshold only", "", *_table(val, False), ""]
    lines += ["## Validation, threshold plus always-human rule", "", *_table(val, True), ""]
    lines += [
        "## Hard rules",
        "",
        "These always escalate, whatever the confidence: a possible vulnerable-customer signal, a "
        "formal complaint, or a predicted intent in `config/always_human_intents.yaml`: "
        + ", ".join(f"`{i}`" for i in always_human)
        + ". Banking77 has no vulnerability or complaint labels, so the tables above apply only "
        "the always-human intent rule; the other two rules are evaluated in `risk_eval.md`.",
        "",
    ]
    return "\n".join(lines)
