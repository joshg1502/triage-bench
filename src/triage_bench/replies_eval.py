"""``triage-bench replies evaluate``: draft replies for validation messages and judge them.

Outputs (all on the validation split; the test set is not used for replies):
- ``results/val/replies/drafts.csv``: one row per message, with the draft, citations, the
  judge's claims and the per-reply flags.
- ``results/replies_eval.md`` and ``results/replies_eval.json``: the headline metrics.
- Human agreement with the judge is read from ``data/reply_review_labels.csv`` when it
  exists (written by ``scripts/review_replies.py``), otherwise reported as pending.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from triage_bench.classifiers.llm import Runner
from triage_bench.config import Config
from triage_bench.labels import intent_name
from triage_bench.llm.client import LLMClient
from triage_bench.pipeline import encoder_for, load_splits, read_predictions
from triage_bench.reply import (
    JUDGE_TEMPLATE,
    REPLY_TEMPLATE,
    KBRetriever,
    claims_json,
    covered_intents,
    judge_request,
    load_kb,
    parse_draft,
    parse_judgement,
    reply_request,
    retrieval_query,
)

REVIEW_N = 30
REVIEW_COLUMNS = ["id", "human_policy_invention", "human_grounded", "notes"]


def eval_sample(cfg: Config, n: int) -> pd.DataFrame:
    """A fixed random sample of validation messages (seed from config)."""
    val = load_splits(cfg).val
    n = min(n, len(val))
    return val.sample(n=n, random_state=cfg.seed).sort_values("id").reset_index(drop=True)


def review_ids(drafts: pd.DataFrame, n: int = REVIEW_N, seed: int = 42) -> list[str]:
    """The fixed subset of drafts shown to the human reviewer."""
    ok = drafts[drafts["error"].fillna("") == ""]
    return ok.sample(n=min(n, len(ok)), random_state=seed)["id"].tolist()


def wilson(k: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return k / n, float(lo), float(hi)


@dataclass
class RepliesResult:
    drafts: pd.DataFrame
    metrics: dict[str, Any]


def run_replies(
    cfg: Config,
    client: LLMClient,
    runner: Runner,
    n: int | None = None,
    log: Callable[[str], None] = print,
) -> RepliesResult:
    n = int(n if n is not None else cfg.get("replies.n_eval", 100))
    k = int(cfg.get("replies.kb_top_k", 3))
    kb = load_kb(cfg.paths.kb)
    by_id = {a.id: a for a in kb}
    covered = covered_intents(kb)
    sample = eval_sample(cfg, n)

    try:
        preds = read_predictions(cfg, "val", "embed_lr").set_index("id")["pred"]
    except FileNotFoundError as e:
        raise FileNotFoundError(
            "Reply drafting uses embed_lr's validation predictions as the predicted intent. "
            "Run `triage-bench evaluate --split val --models embed_lr` first."
        ) from e
    intents = [intent_name(int(preds[i])) for i in sample["id"]]
    texts = sample["text"].tolist()

    retriever = KBRetriever(kb, encoder_for(cfg))
    retrieved = retriever.retrieve(
        [retrieval_query(t, it) for t, it in zip(texts, intents, strict=True)], k
    )
    mock = client.provider_name == "mock"
    draft_reqs = [
        reply_request(t, it, [a for a, _ in r], label=f"reply/val/{i}", mock=mock)
        for t, it, r, i in zip(texts, intents, retrieved, sample["id"], strict=True)
    ]
    drafts = [
        parse_draft(resp, [a for a, _ in r])
        for resp, r in zip(runner(draft_reqs), retrieved, strict=True)
    ]
    log(f"  drafted {len(drafts)} replies ({sum(bool(d.error) for d in drafts)} errors)")

    judge_idx = [i for i, d in enumerate(drafts) if not d.error]
    judge_reqs = [
        judge_request(
            drafts[i].reply,
            [by_id[c] for c in drafts[i].cited_ids if c in by_id],
            label=f"judge/val/{sample['id'][i]}",
            mock=mock,
        )
        for i in judge_idx
    ]
    judgements = dict(zip(judge_idx, map(parse_judgement, runner(judge_reqs)), strict=True))
    log(f"  judged {len(judgements)} replies")

    rows = []
    for i, d in enumerate(drafts):
        j = judgements.get(i)
        gold = intent_name(int(sample["label"][i]))
        rows.append(
            {
                "id": sample["id"][i],
                "text": texts[i],
                "gold_intent": gold,
                "pred_intent": intents[i],
                "gold_intent_covered": gold in covered,
                "retrieved_ids": " ".join(d.retrieved_ids),
                "retrieval_scores": " ".join(f"{s:.3f}" for _, s in retrieved[i]),
                "reply": d.reply,
                "cited_ids": " ".join(d.cited_ids),
                "invalid_citations": " ".join(d.invalid_citations),
                "covered_flag": d.covered,
                "defers": d.defers,
                "n_claims": j.n_claims if j and not j.error else np.nan,
                "n_supported": j.n_supported if j and not j.error else np.nan,
                "grounded": j.grounded if j and not j.error else np.nan,
                "policy_invention": j.policy_invention if j and not j.error else np.nan,
                "claims": claims_json(j) if j and not j.error else "",
                "draft_cost_usd": d.cost_usd,
                "judge_cost_usd": j.cost_usd if j else 0.0,
                "error": d.error or (j.error if j else ""),
            }
        )
    frame = pd.DataFrame(rows)
    metrics = compute_metrics(frame, client, n)
    metrics["human_agreement"] = human_agreement(cfg, frame)
    return RepliesResult(frame, metrics)


def compute_metrics(frame: pd.DataFrame, client: LLMClient, n: int) -> dict[str, Any]:
    ok = frame[frame["error"] == ""]
    n_ok = len(ok)
    pol = int(ok["policy_invention"].astype(bool).sum())
    grounded = int(ok["grounded"].astype(bool).sum())
    claims = int(ok["n_claims"].sum())
    supported = int(ok["n_supported"].sum())
    uncovered = ok[~ok["gold_intent_covered"]]
    covered = ok[ok["gold_intent_covered"]]
    cost = float(frame["draft_cost_usd"].sum() + frame["judge_cost_usd"].sum())

    def ci(k: int, m: int) -> dict[str, float]:
        p, lo, hi = wilson(k, m)
        return {"value": p, "low": lo, "high": hi, "k": k, "n": m}

    return {
        "split": "val",
        "n_requested": n,
        "n_drafted": n_ok,
        "errors": int((frame["error"] != "").sum()),
        "provider": client.provider_name,
        "model": client.model,
        "templates": {"reply": REPLY_TEMPLATE, "judge": JUDGE_TEMPLATE},
        "policy_invention_rate": ci(pol, n_ok),
        "reply_groundedness": ci(grounded, n_ok),
        "claim_groundedness": ci(supported, claims),
        "invalid_citation_rate": ci(int((ok["invalid_citations"] != "").sum()), n_ok),
        "deferral_when_uncovered": ci(int(uncovered["defers"].sum()), len(uncovered)),
        "deferral_when_covered": ci(int(covered["defers"].sum()), len(covered)),
        "api_equivalent_cost_usd": round(cost, 6),
        "cost_per_1k_replies_usd": round(1000 * cost / max(len(frame), 1), 4),
    }


def read_review_labels(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path, dtype=str).fillna("")
    df = df[df["human_policy_invention"].isin(["yes", "no"])]
    return df if len(df) else None


def human_agreement(cfg: Config, frame: pd.DataFrame) -> dict[str, Any]:
    from sklearn.metrics import cohen_kappa_score

    labels = read_review_labels(cfg.paths.data / "reply_review_labels.csv")
    if labels is None:
        return {"status": "pending", "n": 0}
    merged = labels.merge(frame[["id", "policy_invention"]], on="id", how="inner").dropna()
    if merged.empty:
        return {"status": "pending", "n": 0}
    human = (merged["human_policy_invention"] == "yes").to_numpy()
    judge = merged["policy_invention"].astype(bool).to_numpy()
    agree = float((human == judge).mean())
    kappa = float(cohen_kappa_score(human, judge)) if len(set(human) | set(judge)) > 1 else 1.0
    return {
        "status": "reported" if len(merged) >= REVIEW_N else "partial",
        "n": len(merged),
        "agreement": agree,
        "cohen_kappa": kappa,
        "human_policy_invention_rate": float(human.mean()),
        "judge_policy_invention_rate_same_items": float(judge.mean()),
    }


def _pct(m: dict[str, float]) -> str:
    if m["n"] == 0:
        return "n/a (0 messages)"
    return (
        f"{100 * m['value']:.1f}% [{100 * m['low']:.1f}, {100 * m['high']:.1f}] "
        f"({m['k']} of {m['n']})"
    )


def replies_markdown(metrics: dict[str, Any], examples: Sequence[dict[str, Any]] = ()) -> str:
    h = metrics["human_agreement"]
    if h["status"] == "pending":
        human = (
            "**Pending.** Joshua has not yet labelled the 30 review replies. Run "
            "`uv run python scripts/review_replies.py`, then `triage-bench replies evaluate`."
        )
    else:
        human = (
            f"On {h['n']} hand-labelled replies, the judge and Joshua agree on policy invention "
            f"{100 * h['agreement']:.0f}% of the time (Cohen's kappa {h['cohen_kappa']:.2f}). "
            f"Joshua flagged {100 * h['human_policy_invention_rate']:.0f}% of them; the judge "
            f"flagged {100 * h['judge_policy_invention_rate_same_items']:.0f}%."
        )
        if h["status"] == "partial":
            human += f" Partial: {h['n']} of {REVIEW_N} labelled so far."
    lines = [
        "# Reply drafting evaluation",
        "",
        f"{metrics['n_drafted']} replies drafted for a fixed random sample of validation "
        f"messages with `{metrics['provider']}/{metrics['model']}` (templates "
        f"`{metrics['templates']['reply']}`, `{metrics['templates']['judge']}`). The predicted "
        "intent comes from `embed_lr`, and the top 3 Northbank KB articles are retrieved by "
        "embedding similarity. An LLM judge with a fixed rubric checks each factual claim "
        "against the articles the reply cited. 95% Wilson intervals.",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| **Policy invention rate** (replies with any unsupported policy claim) | "
        f"**{_pct(metrics['policy_invention_rate'])}** |",
        f"| Replies with every claim supported | {_pct(metrics['reply_groundedness'])} |",
        f"| Claims supported (claim level) | {_pct(metrics['claim_groundedness'])} |",
        f"| Replies citing an article that was not retrieved | "
        f"{_pct(metrics['invalid_citation_rate'])} |",
        f"| Says a colleague will follow up, when the KB does not cover the true intent | "
        f"{_pct(metrics['deferral_when_uncovered'])} |",
        f"| Says a colleague will follow up, when the KB covers the true intent | "
        f"{_pct(metrics['deferral_when_covered'])} |",
        f"| Errors | {metrics['errors']} |",
        f"| API-equivalent cost per 1,000 replies (draft + judge) | "
        f"${metrics['cost_per_1k_replies_usd']:.2f} |",
        "",
        "## Human agreement with the judge",
        "",
        human,
        "",
        "## Caveats",
        "",
        "- The judge is the same model family as the drafter, which can make it lenient. The "
        "human agreement check above exists to measure this.",
        "- Saying a colleague will follow up is also required for always-human topics (fraud, "
        "lost cards), so deferral on covered intents is not by itself a failure.",
    ]
    if examples:
        lines += ["", "## Replies flagged for policy invention", ""]
        for ex in examples:
            lines += [
                f"**{ex['id']}** ({ex['gold_intent']}): {ex['text']}",
                "",
                f"> {ex['reply']}",
                "",
                "Unsupported: " + "; ".join(ex["unsupported"]),
                "",
            ]
    return "\n".join(lines).rstrip() + "\n"


def write_outputs(cfg: Config, res: RepliesResult) -> list[Path]:
    out_dir = cfg.results_dir / "val" / "replies"
    out_dir.mkdir(parents=True, exist_ok=True)
    drafts_path = out_dir / "drafts.csv"
    res.drafts.to_csv(drafts_path, index=False)
    flagged: list[dict[str, Any]] = []
    bad = res.drafts["policy_invention"].fillna(False).astype(bool)
    for rec in res.drafts[bad].head(5).to_dict("records"):
        claims = json.loads(str(rec["claims"]))
        unsupported = [c["claim"] for c in claims if c["kind"] == "policy" and not c["supported"]]
        flagged.append({str(k): v for k, v in rec.items()} | {"unsupported": unsupported})
    md = cfg.results_dir / "replies_eval.md"
    md.write_text(replies_markdown(res.metrics, flagged))
    js = cfg.results_dir / "replies_eval.json"
    js.write_text(json.dumps(res.metrics, indent=2, sort_keys=True) + "\n")
    return [drafts_path, md, js]
