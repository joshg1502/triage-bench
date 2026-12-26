"""Orchestration for ``triage-bench risk pool`` and ``triage-bench risk evaluate``.

``risk evaluate`` writes ``results/risk_eval.md`` and ``results/risk/*.csv|json`` with three
sections: complaint routing (needs the CFPB sample), the formal-complaint keyword flag, and
the vulnerability flag (needs Joshua's labels; otherwise reported as pending labels).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from triage_bench.classifiers.llm import Runner
from triage_bench.config import Config
from triage_bench.llm.client import LLMClient
from triage_bench.pipeline import encoder_for, load_splits
from triage_bench.risk.cfpb import load_sample
from triage_bench.risk.complaints import (
    complaints_markdown,
    make_cfpb_splits,
    run_complaints,
    write_complaints,
)
from triage_bench.risk.vulnerability import (
    CATEGORIES,
    CHOSEN_DETECTOR,
    RECALL_TARGET,
    SYNTH_PLAN,
    build_pool,
    complaint_flag,
    detect_request,
    evaluate_vulnerability,
    keyword_categories,
    labels_status,
    parse_detection,
    synth_request,
)

POOL_FILE = "vulnerability_candidates.csv"
LABELS_FILE = "vulnerability_labels.csv"
LABEL_COLUMNS = ["id", "vulnerable_signal", "category", "notes"]


def pool_path(cfg: Config) -> Path:
    return cfg.paths.data / POOL_FILE


def labels_path(cfg: Config) -> Path:
    return cfg.paths.data / LABELS_FILE


def read_labels(cfg: Config) -> pd.DataFrame | None:
    p = labels_path(cfg)
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype=str).fillna("")
    df = df[df["vulnerable_signal"].isin(["yes", "no"])]
    return df if len(df) else None


def make_pool(
    cfg: Config,
    client: LLMClient,
    runner: Runner,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> pd.DataFrame:
    out = pool_path(cfg)
    if out.exists() and read_labels(cfg) is not None and not force:
        raise FileExistsError(
            f"{out} already has labels against it in {labels_path(cfg)}. Rebuilding would "
            "change the messages; pass --force only if you mean to start labelling again."
        )
    cfpb = load_sample(cfg.paths.data / "cfpb")
    # Only CFPB training rows, so no complaint-routing test narrative is labelled here.
    cfpb_train = make_cfpb_splits(cfpb, cfg.seed).train
    b77_train = load_splits(cfg).train
    mock = client.provider_name == "mock"
    reqs = [synth_request(cat, n, mock=mock) for cat, n in SYNTH_PLAN.items()]
    synthetic: dict[str, list[str]] = {}
    for (cat, n), resp in zip(SYNTH_PLAN.items(), runner(reqs), strict=True):
        msgs = []
        if not isinstance(resp, Exception) and resp.parsed:
            msgs = [str(m).strip() for m in resp.parsed.get("messages", []) if str(m).strip()]
        synthetic[cat] = msgs[:n]
        log(f"  synthetic {cat}: {len(synthetic[cat])} of {n}")
    pool = build_pool(b77_train, cfpb_train, synthetic, cfg.seed)
    pool.to_csv(out, index=False)
    log(f"Wrote {len(pool)} candidates to {out}")
    return pool


def run_detector(cfg: Config, client: LLMClient, runner: Runner) -> pd.DataFrame:
    pool = pd.read_csv(pool_path(cfg), dtype=str, keep_default_na=False)
    mock = client.provider_name == "mock"
    reqs = [
        detect_request(t, label=f"vuln/{i}", mock=mock)
        for i, t in zip(pool["id"], pool["text"], strict=True)
    ]
    dets = [parse_detection(r) for r in runner(reqs)]
    return pd.DataFrame(
        {
            "id": pool["id"],
            "synthetic": pool["synthetic"].str.lower() == "true",
            "keyword": pool["text"].map(lambda t: bool(keyword_categories(t))),
            "llm_flag": [d.flag for d in dets],
            "llm_prob": [d.probability for d in dets],
            "llm_categories": [" ".join(d.categories) for d in dets],
            "error": [d.error for d in dets],
        }
    )


def complaint_flag_eval(cfg: Config) -> dict[str, Any]:
    """Recall on CFPB test narratives (all are complaints to a regulator) and false-positive
    rate on Banking77 validation messages (support queries, not complaints)."""
    from triage_bench.risk.vulnerability import _rate

    out: dict[str, Any] = {}
    val = load_splits(cfg).val
    fp = int(val["text"].map(complaint_flag).sum())
    out["banking77_val_flag_rate"] = _rate(fp, len(val))
    try:
        test = make_cfpb_splits(load_sample(cfg.paths.data / "cfpb"), cfg.seed).test
    except FileNotFoundError:
        out["cfpb_recall"] = None
        return out
    tp = int(test["narrative"].map(complaint_flag).sum())
    out["cfpb_recall"] = _rate(tp, len(test))
    return out


def _pct(m: dict[str, Any] | None) -> str:
    if not m or m["n"] == 0:
        return "n/a"
    return (
        f"{100 * m['value']:.1f}% [{100 * m['low']:.1f}, {100 * m['high']:.1f}] ({m['k']}/{m['n']})"
    )


def vulnerability_markdown(
    status: str, metrics: dict[str, Any] | None, pool: pd.DataFrame | None
) -> str:
    lines = ["## Vulnerable-customer flag", ""]
    if pool is None:
        lines.append(
            "**Pending.** The candidate pool has not been built yet (it needs the CFPB "
            "sample). Run `triage-bench risk pool --yes`."
        )
        return "\n".join(lines)
    comp = pool.groupby(["source", "stratum"]).size().reset_index(name="n")
    lines += [
        f"Candidate pool: {len(pool)} messages in `data/{POOL_FILE}`.",
        "",
        "| Source | Stratum | n |",
        "|---|---|---:|",
        *[f"| {r.source} | {r.stratum} | {r.n} |" for r in comp.itertuples()],
        "",
    ]
    if status == "pending" or metrics is None:
        lines.append(
            "**Pending labels.** Joshua has not labelled the pool yet. Run "
            "`uv run python scripts/label_vulnerability.py`, then `triage-bench risk evaluate`."
        )
        return "\n".join(lines)
    if status == "partial":
        lines.append(f"**Partial labels:** {metrics['n']} of {len(pool)} labelled so far.\n")
    t = metrics["threshold"]
    ok = metrics["recall_target_achievable"]
    lines += [
        "Recall is the headline metric. The chosen flag is the LLM's own yes/no answer: on "
        f"the natural (non-synthetic) labelled messages ({metrics['positives_natural']} "
        "positives) it had the highest recall and the highest precision of the options "
        "below. It was chosen after seeing these labels, so its row is optimistic; a fresh "
        "labelled sample is needed to confirm it. "
        f"For comparison, the threshold rule flags a message if the keyword pre-filter fires "
        f"or the LLM probability is at least {t:.2f}, the highest threshold that reaches "
        f"recall {RECALL_TARGET:.2f} on the same messages; it is not used. "
        + ("" if ok else f"**Recall {RECALL_TARGET:.2f} is not achievable on this set.** ")
        + "The natural set is enriched with keyword hits, so its precision is not the "
        "precision on live traffic.",
        "",
    ]
    for part in ("natural", "synthetic"):
        m = metrics[part]
        lines += [
            f"**{part.capitalize()} messages**",
            "",
            "| Detector | Recall | Precision | Flag rate |",
            "|---|---|---|---|",
        ]
        for key, name in (
            ("keyword_only", "Keyword pre-filter"),
            (
                "llm_only",
                "**LLM yes/no (chosen)**"
                if CHOSEN_DETECTOR == "llm_only"
                else "LLM (its own yes/no)",
            ),
            ("keyword_or_llm", "Keyword or LLM"),
            ("operating_point", f"Threshold rule (keyword or p >= {t:.2f}), not used"),
        ):
            r = m[key]
            lines.append(
                f"| {name} | {_pct(r['recall'])} | {_pct(r['precision'])} | "
                f"{_pct(r['flag_rate'])} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def complaint_flag_markdown(m: dict[str, Any]) -> str:
    return "\n".join(
        [
            "## Formal-complaint flag",
            "",
            'A keyword rule (for example "formal complaint", "ombudsman", "I want to '
            'complain") that forces escalation.',
            "",
            f"- Flag rate on Banking77 validation messages (ordinary support queries): "
            f"{_pct(m['banking77_val_flag_rate'])}.",
            f"- Recall on CFPB test narratives (every one is a complaint to a regulator): "
            f"{_pct(m['cfpb_recall']) if m.get('cfpb_recall') else 'pending the CFPB sample'}.",
            "",
            "CFPB narratives are complaints by construction but rarely use the word, so low "
            "recall there means the keyword rule catches only customers who say they are "
            "complaining. In a UK firm, any expression of dissatisfaction can count as a "
            "complaint (see docs/RISK.md), so this rule is a floor, not a complaint detector.",
        ]
    )


def run_risk(
    cfg: Config,
    client: LLMClient,
    runner: Runner,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    out_dir = cfg.results_dir / "risk"
    out_dir.mkdir(parents=True, exist_ok=True)
    sections = [
        "# Risk evaluation",
        "",
        "Complaint routing, the formal-complaint flag and the vulnerable-customer flag. "
        "See docs/RISK.md for why these flags override automation.",
        "",
    ]
    summary: dict[str, Any] = {}

    # Complaint routing
    try:
        res = run_complaints(cfg, client, runner, encoder_for(cfg), log=log)
        write_complaints(cfg, res)
        sections.append(complaints_markdown(res.scores, res.mapping))
        summary["complaints"] = res.scores.to_dict("records")
    except FileNotFoundError:
        sections.append(
            "## Complaint routing (CFPB narratives)\n\n**Pending data.** The CFPB sample is not "
            "present. See `triage-bench data fetch --cfpb`."
        )
        summary["complaints"] = None
    sections.append("")

    # Formal-complaint flag
    cf = complaint_flag_eval(cfg)
    sections += [complaint_flag_markdown(cf), ""]
    summary["complaint_flag"] = cf

    # Vulnerability
    pool = (
        pd.read_csv(pool_path(cfg), dtype=str, keep_default_na=False)
        if pool_path(cfg).exists()
        else None
    )
    labels = read_labels(cfg)
    status = labels_status(labels, pool["id"].tolist() if pool is not None else [])
    metrics = None
    if pool is not None:
        det = run_detector(cfg, client, runner)
        det.to_csv(out_dir / "vulnerability_detections.csv", index=False)
        if labels is not None:
            merged = det.merge(labels[["id", "vulnerable_signal"]], on="id")
            merged["label"] = merged["vulnerable_signal"] == "yes"
            metrics = evaluate_vulnerability(merged)
            metrics["n"] = len(merged)
    sections.append(vulnerability_markdown(status, metrics, pool))
    summary["vulnerability"] = {
        "status": status,
        "metrics": metrics,
        "categories": list(CATEGORIES),
    }
    summary["llm_usage"] = client.usage.as_dict()

    (cfg.results_dir / "risk_eval.md").write_text("\n".join(sections).rstrip() + "\n")
    (out_dir / "risk_eval.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n"
    )
    return summary
