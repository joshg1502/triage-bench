"""``triage-bench report``: regenerate reports from saved predictions and write the manifest.

It never calls a provider: LLM-backed sections (replies, risk) are rebuilt in replay mode
from the committed cache. ``results/run_manifest.json`` records the git commit, package
versions, model IDs, seeds, sample sizes, LLM spend, cache files and dataset/cache hashes.
README tables between ``<!-- results:NAME -->`` and ``<!-- /results:NAME -->`` markers are
rewritten from ``results/``.
"""

from __future__ import annotations

import json
import math
import platform
import re
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

from triage_bench.config import Config
from triage_bench.data import data_hashes, sha256_file
from triage_bench.testlock import git_commit, read_lock

PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "statsmodels",
    "sentence-transformers",
    "torch",
    "anthropic",
    "httpx",
    "streamlit",
    "matplotlib",
)
FINAL_CACHE_FILES = (
    "val-haiku-v2.jsonl",
    "test-haiku.jsonl",
    "replies-val.jsonl",
    "risk-pool.jsonl",
    "risk.jsonl",
    "showcase.jsonl",
)
LLM_MODELS = ("llm_zeroshot", "llm_fewshot_knn")
LOCAL_MODELS = ("tfidf_lr", "embed_lr")


def cache_costs(cache_dir: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for p in sorted(cache_dir.glob("*.jsonl*")):
        n, cost, models = 0, 0.0, set()
        for line in p.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                n += 1
                cost += float(e.get("cost_usd") or 0.0)
                models.add(str(e.get("model_id")))
        out[p.name] = {
            "entries": n,
            "api_equivalent_cost_usd": round(cost, 4),
            "model_ids": sorted(models),
            "sha256": sha256_file(p),
            "final_run": p.name in FINAL_CACHE_FILES,
        }
    return out


def package_versions() -> dict[str, str]:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def build_manifest(cfg: Config) -> dict[str, Any]:
    res = cfg.results_dir
    caches = cache_costs(res / "llm_cache")
    final = {k: v for k, v in caches.items() if v["final_run"]}
    cfpb_manifest = cfg.paths.data / "cfpb" / "manifest.json"
    test_runs = (
        json.loads((res / "llm_runs.json").read_text()) if (res / "llm_runs.json").exists() else {}
    )
    val_runs_p = res / "val" / "llm_runs.json"
    val_runs = json.loads(val_runs_p.read_text()) if val_runs_p.exists() else {}
    replies_p = res / "replies_eval.json"
    replies = json.loads(replies_p.read_text()) if replies_p.exists() else {}
    return {
        "git_commit": git_commit(cfg.paths.root),
        "python": platform.python_version(),
        "packages": package_versions(),
        "seed": cfg.seed,
        "llm": {
            "provider": cfg.get("llm.provider"),
            "model_alias": cfg.get("llm.model"),
            "model_ids": sorted({m for v in final.values() for m in v["model_ids"]}),
            "note": "The owner's runs used the claude_code provider and needed no API key.",
        },
        "encoder": cfg.get("models.embed_lr.encoder"),
        "sample_sizes": {
            "llm_val": {k: v.get("n") for k, v in val_runs.items()},
            "llm_test": {k: v.get("n") for k, v in test_runs.items()},
            "replies_val": replies.get("n_drafted"),
        },
        "test_split": {
            "live_runs": read_lock(res)["live_test_runs"],
            "evaluated_once": len(read_lock(res)["live_test_runs"]) == 1,
        },
        "llm_spend_api_equivalent_usd": {
            "final_run_total": round(sum(v["api_equivalent_cost_usd"] for v in final.values()), 4),
            "all_cache_files_total": round(
                sum(v["api_equivalent_cost_usd"] for v in caches.values()), 4
            ),
            "note": "API-equivalent figures reported by the provider; the owner's claude_code "
            "runs were covered by a Claude subscription, not billed per token.",
        },
        "cache_files": caches,
        "dataset_sha256": {
            "banking77": data_hashes(cfg.paths.banking77) if cfg.paths.banking77.exists() else {},
            "cfpb": json.loads(cfpb_manifest.read_text()) if cfpb_manifest.exists() else None,
            "cfpb_llm_sample": sha256_file(cfg.paths.data / "cfpb_llm_sample.csv")
            if (cfg.paths.data / "cfpb_llm_sample.csv").exists()
            else None,
            "vulnerability_candidates": sha256_file(cfg.paths.data / "vulnerability_candidates.csv")
            if (cfg.paths.data / "vulnerability_candidates.csv").exists()
            else None,
        },
    }


# --------------------------------------------------------------------- README tables


def headline(cfg: Config) -> dict[str, Any]:
    """The README's headline numbers, all read from results files."""
    res = cfg.results_dir
    bench = pd.read_csv(res / "benchmark.csv")
    esc = pd.read_csv(res / "escalation.csv")
    rec = json.loads((res / "recommendation.json").read_text())
    mc = pd.read_csv(res / "mcnemar.csv")
    matched = bench[bench["sample"].str.startswith("matched")]

    def row(m: str) -> pd.Series:
        return matched[matched["model"] == m].iloc[0]

    pol = rec["policy"]
    t = esc[esc["model"] == pol].iloc[0]
    pair = mc[(mc["a"] == "embed_lr") & (mc["b"] == "llm_fewshot_knn")].iloc[0]
    emb, fs = row("embed_lr"), row("llm_fewshot_knn")
    return {
        "policy": pol,
        "threshold": rec["threshold"],
        "coverage": float(t["coverage"]),
        "accuracy_automated": float(t["accuracy_automated"]),
        "misrouted_per_10k": round(float(t["misrouted_per_10k"])),
        "coverage_with_rules": float(t["coverage_rules"]),
        "embed_acc": float(emb["accuracy"]),
        "fewshot_acc": float(fs["accuracy"]),
        "fewshot_cost_per_1k": float(fs["cost_per_1000_usd"]),
        "fewshot_latency_mean_s": float(fs["latency_mean_ms"]) / 1000,
        "gain_points": 100 * (float(fs["accuracy"]) - float(emb["accuracy"])),
        "embed_vs_fewshot_p_holm": float(pair["p_holm"]),
        "embed_vs_fewshot_significant": bool(pair["p_holm"] < 0.05),
    }


def results_table(cfg: Config) -> str:
    bench = pd.read_csv(cfg.results_dir / "benchmark.csv")
    m = bench[bench["sample"].str.startswith("matched")]
    lines = [
        "| Model | Accuracy [95% CI] | Macro-F1 | ECE | p95 latency | API-equiv. $ / 1k |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, r in m.iterrows():
        lines.append(
            f"| `{r['model']}` | {100 * r['accuracy']:.1f} [{100 * r['accuracy_lo']:.1f}, "
            f"{100 * r['accuracy_hi']:.1f}] | {100 * r['macro_f1']:.1f} | {r['ece']:.3f} | "
            f"{r['latency_p95_ms']:,.0f} ms | {r['cost_per_1000_usd']:.2f} |"
        )
    return "\n".join(lines)


def headline_paragraph(cfg: Config) -> str:
    h = headline(cfg)
    target = json.loads((cfg.results_dir / "recommendation.json").read_text())["target_accuracy"]
    met = h["accuracy_automated"] >= target
    sig = (
        "a statistically significant" if h["embed_vs_fewshot_significant"] else "a non-significant"
    )
    return (
        f"At a {100 * target:.0f}% accuracy target set on validation, the recommended policy "
        f"(`{h['policy']}` at confidence threshold {h['threshold']:.3f}) automates "
        f"**{100 * h['coverage']:.1f}%** of test messages with **{h['misrouted_per_10k']} "
        f"misroutes per 10,000**; accuracy on the automated messages was "
        f"{100 * h['accuracy_automated']:.1f}%, "
        + ("meeting the target" if met else "just under the target")
        + f". With the always-human rules it automates {100 * h['coverage_with_rules']:.1f}%. "
        f"The few-shot LLM classifier is {h['gain_points']:.1f} points more accurate than the "
        f"embedding baseline ({100 * h['fewshot_acc']:.1f}% against {100 * h['embed_acc']:.1f}% "
        f"on the same 770 test messages), {sig} gain (Holm-corrected McNemar "
        f"p = {h['embed_vs_fewshot_p_holm']:.2f}), at about ${h['fewshot_cost_per_1k']:.2f} per "
        "1,000 messages (API-equivalent) and "
        f"{h['fewshot_latency_mean_s']:.1f} s per message through the Claude Code CLI."
    )


def ab_sample_size(cfg: Config) -> dict[str, Any]:
    """Per-arm sample size for a two-sided test on mean time to resolution, randomised at
    customer level, inflated by the design effect for repeat contacts. Inputs are
    illustrative assumptions from config, not measurements."""
    from scipy.stats import norm

    a = cfg.get("ab_test")
    mde = a["baseline_mean_hours_to_resolution"] * a["minimum_detectable_relative_change"]
    z = norm.ppf(1 - a["alpha"] / 2) + norm.ppf(a["power"])
    n_contacts = 2 * (z * a["sd_hours"] / mde) ** 2
    deff = 1 + (a["contacts_per_customer"] - 1) * a["intra_customer_correlation"]
    n_contacts_adj = n_contacts * deff
    return {
        "assumptions": a,
        "minimum_detectable_difference_hours": mde,
        "contacts_per_arm_unclustered": math.ceil(n_contacts),
        "design_effect": deff,
        "contacts_per_arm": math.ceil(n_contacts_adj),
        "customers_per_arm": math.ceil(n_contacts_adj / a["contacts_per_customer"]),
        "note": "Illustrative: the inputs are assumptions, not measurements.",
    }


def _ci(m: dict[str, Any]) -> str:
    return f"{100 * m['value']:.1f}% [{100 * m['low']:.1f}, {100 * m['high']:.1f}]"


def replies_block(cfg: Config) -> str:
    p = cfg.results_dir / "replies_eval.json"
    if not p.exists():
        return "_Reply evaluation not run yet._"
    m = json.loads(p.read_text())
    h = m["human_agreement"]
    if h["status"] != "pending":
        n = h["n"]
        agree = round(h["agreement"] * n)
        hum = round(h["human_policy_invention_rate"] * n)
        jud = round(h["judge_policy_invention_rate_same_items"] * n)
        human = (
            f"Judge–human agreement on {n} hand-labelled replies: **{agree} of {n}** "
            f"({100 * h['agreement']:.0f}%), Cohen's kappa {h['cohen_kappa']:.2f}. "
            f"Joshua flagged {hum} and the judge flagged {jud}; with so few flags, kappa "
            f"says little, so see the disagreements in the replies report."
        )
    else:
        human = "Judge–human agreement: **pending** (Joshua's 30 hand labels are not in yet)."
    return (
        f"- Policy invention rate: **{_ci(m['policy_invention_rate'])}** of "
        f"{m['n_drafted']} validation replies had at least one unsupported policy claim.\n"
        f"- Claims supported by a cited article: {_ci(m['claim_groundedness'])}.\n"
        f"- Said a colleague would follow up when the KB did not cover the question: "
        f"{m['deferral_when_uncovered']['k']} of {m['deferral_when_uncovered']['n']}.\n"
        f"- {human}"
    )


def risk_block(cfg: Config) -> str:
    p = cfg.results_dir / "risk" / "risk_eval.json"
    if not p.exists():
        return "_Risk evaluation not run yet._"
    s = json.loads(p.read_text())
    lines = []
    comp = s.get("complaints")
    if comp:
        df = pd.DataFrame(comp)
        sub = df[df["sample"].str.startswith("LLM")]
        for target, name in (("family", "product family"), ("issue_label", "issue")):
            t = sub[sub["target"] == target].set_index("model")["accuracy"]
            lines.append(
                f"- CFPB complaint routing, {name} accuracy on {len(sub) and int(sub['n'].iloc[0])}"
                f" test narratives: "
                + ", ".join(f"`{m}` {100 * v:.1f}%" for m, v in t.items())
                + "."
            )
    cf = s["complaint_flag"]
    if cf.get("cfpb_recall"):
        lines.append(
            f"- Formal-complaint keyword rule: catches {_ci(cf['cfpb_recall'])} of CFPB "
            f"complaints and flags {_ci(cf['banking77_val_flag_rate'])} of ordinary "
            "Banking77 messages."
        )
    v = s["vulnerability"]
    if v["status"] == "pending":
        lines.append(
            "- Vulnerability flag: **pending labels** (Joshua's 300 labels are not in yet)."
        )
    elif v["metrics"]:
        m = v["metrics"]
        op = m["natural"][m.get("chosen_detector", "operating_point")]
        r = op["recall"]
        lines.append(
            f"- Vulnerability flag (LLM yes/no, {v['status']} labels): caught "
            f"**{r['k']} of {r['n']}** vulnerable customers in the natural messages, recall "
            f"{_ci(r)}, precision {_ci(op['precision'])}. Chosen after seeing these labels, "
            "so optimistic."
        )
    return "\n".join(lines)


def ab_block(cfg: Config) -> str:
    p = cfg.results_dir / "ab_sample_size.json"
    if not p.exists():
        return "_Run `triage-bench report`._"
    a = json.loads(p.read_text())
    s = a["assumptions"]
    base = s["baseline_mean_hours_to_resolution"]
    mde = 100 * s["minimum_detectable_relative_change"]
    return (
        f"With illustrative assumptions (mean time to resolution {base:.0f} "
        f"hours, standard deviation {s['sd_hours']:.0f} hours, {mde:.0f}% "
        f"minimum detectable change, alpha {s['alpha']}, power {s['power']:.0%}, "
        f"{s['contacts_per_customer']} contacts per customer with intra-customer correlation "
        f"{s['intra_customer_correlation']}), the test needs about **{a['customers_per_arm']:,} "
        f"customers ({a['contacts_per_arm']:,} contacts) per arm**. "
        "Source: `results/ab_sample_size.json`."
    )


def replace_block(text: str, name: str, body: str) -> str:
    pat = re.compile(rf"(<!-- results:{name} -->\n).*?(\n<!-- /results:{name} -->)", re.S)
    if not pat.search(text):
        return text
    return pat.sub(lambda m: m.group(1) + body + m.group(2), text)


def update_readme(cfg: Config) -> bool:
    readme = cfg.paths.root / "README.md"
    if not readme.exists() or not (cfg.results_dir / "recommendation.json").exists():
        return False
    text = readme.read_text()
    new = replace_block(text, "benchmark", results_table(cfg))
    new = replace_block(new, "headline", headline_paragraph(cfg))
    new = replace_block(new, "replies", replies_block(cfg))
    new = replace_block(new, "risk", risk_block(cfg))
    new = replace_block(new, "ab", ab_block(cfg))
    if new != text:
        readme.write_text(new)
    return new != text


def run_report(cfg: Config, log: Callable[[str], None] = print) -> list[Path]:
    """Regenerate summaries, escalation, figures and the manifest from saved files."""
    from triage_bench.escalation_analysis import run_escalation
    from triage_bench.pipeline import read_llm_runs, summarise
    from triage_bench.plots import make_all

    written: list[Path] = []
    res = cfg.results_dir
    val_llm = [m for m in LLM_MODELS if m in read_llm_runs(cfg, "val")]
    summarise(cfg, "val", [*LOCAL_MODELS, *val_llm], val_llm, llm_per_class=0)
    if (res / "llm_runs.json").exists():
        test_llm = [m for m in LLM_MODELS if m in read_llm_runs(cfg, "test")]
        summarise(cfg, "test", [*LOCAL_MODELS, *test_llm], test_llm)
    out = run_escalation(cfg, log=log)
    make_all(res / "val", res / "val" / "figures", "val", out["target"])
    if (res / "benchmark.csv").exists():
        make_all(res, res / "figures", "test", out["target"])
    ab = ab_sample_size(cfg)
    (res / "ab_sample_size.json").write_text(json.dumps(ab, indent=2, sort_keys=True) + "\n")
    written.append(res / "ab_sample_size.json")
    manifest = build_manifest(cfg)
    (res / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    written.append(res / "run_manifest.json")
    if update_readme(cfg):
        log("Updated README results table.")
    return written
