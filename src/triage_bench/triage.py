"""Triage one message on the free local path: ``embed_lr`` plus the escalation rules.

Used by ``triage-bench predict`` and the demo. It never calls an LLM.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from triage_bench.classifiers.base import IntentClassifier
from triage_bench.config import Config
from triage_bench.escalation import NEVER, Decision, decide
from triage_bench.labels import intent_name
from triage_bench.pipeline import load_local, split_dir

LOCAL_MODEL = "embed_lr"


@dataclass
class TriageResult:
    model: str
    intent: str
    confidence: float
    top3: list[tuple[str, float]]
    threshold: float
    decision: Decision
    flags: dict[str, bool] = field(default_factory=dict)


def load_threshold(cfg: Config, model: str = LOCAL_MODEL) -> float:
    path = split_dir(cfg, "val") / "thresholds.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run `triage-bench escalation` first.")
    data = json.loads(path.read_text())
    return float(data["thresholds"].get(model, NEVER))


def triage_message(
    cfg: Config,
    message: str,
    clf: IntentClassifier | None = None,
    threshold: float | None = None,
    vulnerable: bool = False,
    complaint: bool = False,
) -> TriageResult:
    clf = clf or load_local(cfg, LOCAL_MODEL)
    thr = load_threshold(cfg) if threshold is None else threshold
    pred = clf.predict([message])[0]
    intent = intent_name(pred.label)
    decision = decide(intent, pred.confidence, thr, cfg.always_human, vulnerable, complaint)
    return TriageResult(
        model=clf.name,
        intent=intent,
        confidence=pred.confidence,
        top3=[(intent_name(lab), c) for lab, c in pred.top3],
        threshold=thr,
        decision=decision,
        flags={"vulnerable": vulnerable, "complaint": complaint},
    )
