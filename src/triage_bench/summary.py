"""The validation results summary printed before the one-off test run (build stage 5)."""

from __future__ import annotations

import json

import pandas as pd

from triage_bench.config import Config
from triage_bench.pipeline import split_dir


def validation_summary(cfg: Config) -> str:
    v = split_dir(cfg, "val")
    out = ["=" * 78, "VALIDATION RESULTS SUMMARY (review before the one-off test run)", "=" * 78]
    bench_p = v / "benchmark.csv"
    if not bench_p.exists():
        return "\n".join([*out, "No validation results yet. Run `triage-bench evaluate`."])
    bench = pd.read_csv(bench_p)
    for sample, g in bench.groupby("sample", sort=False):
        out += ["", f"Benchmark: {sample}"]
        out.append(
            f"  {'model':<17} {'accuracy [95% CI]':<21} {'macro-F1':>8} {'ECE':>6} "
            f"{'errors':>6} {'p95 ms':>8} {'$/1k':>7}"
        )
        for _, r in g.iterrows():
            lo, hi = 100 * r["accuracy_lo"], 100 * r["accuracy_hi"]
            acc = f"{100 * r['accuracy']:.1f} [{lo:.1f}, {hi:.1f}]"
            out.append(
                f"  {r['model']:<17} {acc:<21} {100 * r['macro_f1']:>8.1f} {r['ece']:>6.3f} "
                f"{r['errors']:>6} {r['latency_p95_ms']:>8.0f} {r['cost_per_1000_usd']:>7.3f}"
            )
    mc = v / "mcnemar.csv"
    if mc.exists():
        out += ["", "McNemar (Holm-corrected p):"]
        for _, r in pd.read_csv(mc).iterrows():
            sig = "significant" if r["p_holm"] < 0.05 else "not significant"
            out.append(
                f"  {r['a']} vs {r['b']}: {int(r['a_only'])} vs {int(r['b_only'])} "
                f"discordant, p={r['p_holm']:.3g} ({sig})"
            )
    sc = v / "self_consistency.csv"
    if sc.exists():
        out += ["", "LLM confidence (ECE, lower is better):"]
        for _, r in pd.read_csv(sc).iterrows():
            out.append(
                f"  {r['model']}: stated {r['ece_stated']:.3f}, self-consistency "
                f"{r['ece_self_consistency']:.3f} -> use {r['chosen']}"
            )
    esc = v / "escalation.csv"
    if esc.exists():
        t = json.loads((v / "thresholds.json").read_text())["target_accuracy"]
        out += ["", f"Escalation at {100 * t:.0f}% target (validation, in-sample):"]
        for _, r in pd.read_csv(esc).sort_values("coverage", ascending=False).iterrows():
            thr = "none" if r["threshold"] == float("inf") else f"{r['threshold']:.3f}"
            out.append(
                f"  {r['model']:<17} threshold {thr:>6}  coverage {100 * r['coverage']:5.1f}%  "
                f"misrouted/10k {r['misrouted_per_10k']:5.0f}  "
                f"(with always-human rule: coverage {100 * r['coverage_rules']:.1f}%)"
            )
    runs = v / "llm_runs.json"
    if runs.exists():
        spend = sum(r["api_equivalent_cost_usd"] for r in json.loads(runs.read_text()).values())
        out += ["", f"LLM spend on the final validation predictions: ${spend:.2f} API-equivalent."]
    n = int(cfg.get("eval.llm_sample_per_class")) * 77
    out += [
        "",
        f"The test run evaluates LLMs on a stratified sample of {n} test messages and the",
        "local models on the full test set and on the same sample. It can be run once.",
        "=" * 78,
    ]
    return "\n".join(out)
