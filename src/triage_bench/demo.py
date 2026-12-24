"""Demo support: a small committed model head, the free live path, and cached showcases.

The hosted demo never calls an LLM on the owner's behalf. It needs only:
- ``app/model/embed_lr_head.npz``: the logistic-regression head of ``embed_lr`` (about
  120 KB), so the app can classify with the open encoder downloaded at start-up;
- ``app/model/meta.json``: encoder name, threshold and provenance;
- ``app/cache/showcase.json``: the full LLM pipeline run once on the 10 examples in
  ``app/examples.yaml`` on the owner's machine (``triage-bench demo precompute --yes``).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from triage_bench.classifiers.llm import Runner
from triage_bench.config import Config
from triage_bench.encoders import Encoder
from triage_bench.escalation import Decision, decide
from triage_bench.labels import INTENTS
from triage_bench.llm.client import LLMClient
from triage_bench.risk.vulnerability import (
    complaint_flag,
    detect_request,
    keyword_categories,
    parse_detection,
)

HEAD_FILE = "embed_lr_head.npz"
META_FILE = "meta.json"
SHOWCASE_FILE = "showcase.json"
EXAMPLES_FILE = "examples.yaml"
SHOWCASE_MODEL = "llm_fewshot_knn"


def app_dir(cfg: Config) -> Path:
    return cfg.paths.root / "app"


# --------------------------------------------------------------------- model head


def export_head(cfg: Config) -> Path:
    """Write the trained embed_lr head and its threshold into app/model/."""
    from triage_bench.pipeline import load_local
    from triage_bench.triage import load_threshold

    clf: Any = load_local(cfg, "embed_lr")
    lr = clf.clf
    out = app_dir(cfg) / "model"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / HEAD_FILE,
        coef=lr.coef_.astype(np.float32),
        intercept=lr.intercept_.astype(np.float32),
        classes=np.asarray(lr.classes_, dtype=np.int64),
    )
    meta = {
        "encoder": str(cfg.get("models.embed_lr.encoder")),
        "C": float(clf.C),
        "threshold": load_threshold(cfg),
        "target_accuracy": float(cfg.get("escalation.target_accuracy")),
        "trained_on": "Banking77 train split (validation held out)",
    }
    (out / META_FILE).write_text(json.dumps(meta, indent=2) + "\n")
    return out / HEAD_FILE


@dataclass
class DemoModel:
    """embed_lr as encoder + softmax head, without scikit-learn objects or training data."""

    encoder: Encoder
    coef: np.ndarray
    intercept: np.ndarray
    classes: np.ndarray
    threshold: float

    @classmethod
    def load(cls, model_dir: Path, encoder: Encoder) -> DemoModel:
        with np.load(model_dir / HEAD_FILE) as d:
            coef, intercept, classes = d["coef"], d["intercept"], d["classes"]
        meta = json.loads((model_dir / META_FILE).read_text())
        return cls(encoder, coef, intercept, classes, float(meta["threshold"]))

    def proba(self, texts: list[str]) -> np.ndarray:
        x = self.encoder.encode(texts, use_cache=False)
        z = x @ self.coef.T + self.intercept
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        out: np.ndarray = e / e.sum(axis=1, keepdims=True)
        return out


@dataclass
class LiveResult:
    intent: str
    confidence: float
    top3: list[tuple[str, float]]
    threshold: float
    vulnerability_keywords: list[str]
    complaint: bool
    decision: Decision


def live_triage(model: DemoModel, message: str, always_human: list[str]) -> LiveResult:
    """The free path: embed_lr, keyword vulnerability pre-filter, keyword complaint flag."""
    p = model.proba([message])[0]
    order = np.argsort(-p)[:3]
    top3 = [(INTENTS[int(model.classes[i])], float(p[i])) for i in order]
    vuln = keyword_categories(message)
    comp = complaint_flag(message)
    decision = decide(top3[0][0], top3[0][1], model.threshold, always_human, bool(vuln), comp)
    return LiveResult(top3[0][0], top3[0][1], top3, model.threshold, vuln, comp, decision)


# --------------------------------------------------------------------- showcase


def load_examples(path: Path) -> list[dict[str, str]]:
    with path.open() as f:
        data: list[dict[str, str]] = yaml.safe_load(f)["examples"]
    return data


@dataclass
class Showcase:
    title: str
    kind: str
    message: str
    intent: str
    confidence: float
    top3: list[tuple[str, float]]
    threshold: float
    vulnerability_keywords: list[str]
    vulnerability_llm: dict[str, Any]
    complaint: bool
    decision: dict[str, Any]
    reply: str
    cited_ids: list[str]
    covered: bool
    extra: dict[str, Any] = field(default_factory=dict)


def precompute_showcase(
    cfg: Config, client: LLMClient, runner: Runner, log: Callable[[str], None] = print
) -> dict[str, Any]:
    from triage_bench.labels import intent_name
    from triage_bench.pipeline import build_llm, encoder_for
    from triage_bench.reply import KBRetriever, load_kb, parse_draft, reply_request
    from triage_bench.reply import retrieval_query as rq

    examples = load_examples(app_dir(cfg) / EXAMPLES_FILE)
    texts = [e["message"] for e in examples]
    thresholds = json.loads((cfg.results_dir / "val" / "thresholds.json").read_text())
    thr = float(thresholds["thresholds"][SHOWCASE_MODEL])

    clf = build_llm(cfg, SHOWCASE_MODEL, client, runner)
    preds = clf.predict(texts)
    det = [
        parse_detection(r)
        for r in runner([detect_request(t, f"showcase/vuln/{i}") for i, t in enumerate(texts)])
    ]
    kb = load_kb(cfg.paths.kb)
    retriever = KBRetriever(kb, encoder_for(cfg))
    intents = [intent_name(p.label) if not p.error else None for p in preds]
    hits = retriever.retrieve(
        [rq(t, it) for t, it in zip(texts, intents, strict=True)],
        int(cfg.get("replies.kb_top_k", 3)),
    )
    drafts = [
        parse_draft(r, [a for a, _ in h])
        for r, h in zip(
            runner(
                [
                    reply_request(t, it, [a for a, _ in h], label=f"showcase/reply/{i}")
                    for i, (t, it, h) in enumerate(zip(texts, intents, hits, strict=True))
                ]
            ),
            hits,
            strict=True,
        )
    ]
    items = []
    for e, p, d, v, it in zip(examples, preds, drafts, det, intents, strict=True):
        vk = keyword_categories(e["message"])
        comp = complaint_flag(e["message"])
        dec = decide(it or "unknown", p.confidence, thr, cfg.always_human, bool(vk) or v.flag, comp)
        items.append(
            Showcase(
                title=e["title"],
                kind=e["kind"],
                message=e["message"],
                intent=it or f"error: {p.error}",
                confidence=p.confidence,
                top3=[(intent_name(lab), c) for lab, c in p.top3],
                threshold=thr,
                vulnerability_keywords=vk,
                vulnerability_llm={
                    "flag": v.flag,
                    "probability": v.probability,
                    "categories": v.categories,
                    "evidence": v.evidence,
                },
                complaint=comp,
                decision={"action": dec.action, "reasons": dec.reasons},
                reply=d.reply,
                cited_ids=d.cited_ids,
                covered=d.covered,
            )
        )
        log(f"  {e['title']}: {it} ({p.confidence:.2f}) -> {dec.action}")
    usage = client.usage.as_dict()
    payload = {
        "provider": client.provider_name,
        "model": client.model,
        "model_ids": usage["model_ids"],
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "api_equivalent_cost_usd": usage["api_equivalent_cost_usd"],
        "classifier": SHOWCASE_MODEL,
        "threshold": thr,
        "examples": [asdict(i) for i in items],
    }
    out = app_dir(cfg) / "cache" / SHOWCASE_FILE
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return payload


def load_showcase(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def model_label(showcase: dict[str, Any]) -> str:
    ids = showcase.get("model_ids") or [showcase.get("model", "?")]
    return f"Precomputed with {', '.join(ids)} on {showcase.get('date', '?')}"
