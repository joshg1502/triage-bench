"""Escalation policy: when to automate and when to hand a message to a human.

1. A **selective-prediction curve** per classifier: sweep the confidence threshold, and at
   each value record coverage (share automated) and accuracy on the automated share.
2. The **threshold** is the one that maximises coverage subject to accuracy on automated
   items >= a target (default 97%), chosen on validation only.
3. **Hard rules** override the threshold: always escalate on a vulnerability flag, a formal
   complaint, or an intent in the configured always-human list.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

NEVER = float("inf")  # threshold that automates nothing


def selective_curve(confidence: ArrayLike, correct: ArrayLike) -> pd.DataFrame:
    """One row per distinct confidence value t: automate everything with confidence >= t."""
    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(correct, dtype=bool)
    n = len(conf)
    order = np.argsort(-conf, kind="stable")
    c_sorted, ok_sorted = conf[order], corr[order]
    cum_ok = np.cumsum(ok_sorted)
    rows = []
    # Only the last index of each run of equal confidences is a valid cut.
    for i in range(n):
        if i + 1 < n and c_sorted[i + 1] == c_sorted[i]:
            continue
        n_auto = i + 1
        rows.append(
            {
                "threshold": float(c_sorted[i]),
                "n_auto": n_auto,
                "coverage": n_auto / n,
                "accuracy": float(cum_ok[i] / n_auto),
            }
        )
    return pd.DataFrame(rows, columns=["threshold", "n_auto", "coverage", "accuracy"])


def choose_threshold(confidence: ArrayLike, correct: ArrayLike, target: float) -> float:
    """Lowest threshold (so highest coverage) whose automated accuracy meets ``target``.

    Returns ``inf`` when no threshold meets the target: automate nothing.
    """
    curve = selective_curve(confidence, correct)
    ok = curve[curve["accuracy"] >= target]
    if ok.empty:
        return NEVER
    best = int(np.argmax(ok["coverage"].to_numpy()))
    return float(ok["threshold"].to_numpy()[best])


@dataclass(frozen=True)
class PolicyOutcome:
    n: int
    n_auto: int
    n_auto_wrong: int

    @property
    def coverage(self) -> float:
        return self.n_auto / self.n if self.n else float("nan")

    @property
    def accuracy_automated(self) -> float:
        return 1 - self.n_auto_wrong / self.n_auto if self.n_auto else float("nan")

    def per_10k(self) -> dict[str, float]:
        """Business framing: out of 10,000 messages."""
        scale = 10_000 / self.n if self.n else float("nan")
        return {
            "automated": self.n_auto * scale,
            "misrouted": self.n_auto_wrong * scale,
            "to_agents": (self.n - self.n_auto) * scale,
        }


def apply_threshold(
    confidence: ArrayLike, correct: ArrayLike, threshold: float, forced: ArrayLike | None = None
) -> PolicyOutcome:
    """Outcome of automating ``confidence >= threshold``, except where ``forced`` escalates."""
    conf = np.asarray(confidence, dtype=float)
    corr = np.asarray(correct, dtype=bool)
    auto = conf >= threshold
    if forced is not None:
        auto &= ~np.asarray(forced, dtype=bool)
    return PolicyOutcome(
        n=len(conf), n_auto=int(auto.sum()), n_auto_wrong=int((auto & ~corr).sum())
    )


# --------------------------------------------------------------------------- decisions


@dataclass
class Decision:
    action: str  # "automate" or "escalate"
    reasons: list[str] = field(default_factory=list)

    @property
    def automate(self) -> bool:
        return self.action == "automate"


def decide(
    intent: str,
    confidence: float,
    threshold: float,
    always_human: Sequence[str],
    vulnerable: bool = False,
    complaint: bool = False,
) -> Decision:
    """Automate or escalate one message, with every reason that applies."""
    reasons = []
    if vulnerable:
        reasons.append("possible vulnerable-customer signal: mandatory human handling")
    if complaint:
        reasons.append("formal complaint: routed to the complaints team")
    if intent in always_human:
        reasons.append(f"always-human intent ({intent})")
    if confidence < threshold:
        t = "never (no threshold met the target)" if threshold == NEVER else f"{threshold:.3f}"
        reasons.append(f"confidence {confidence:.3f} below threshold {t}")
    if reasons:
        return Decision("escalate", reasons)
    return Decision(
        "automate", [f"confidence {confidence:.3f} at or above threshold {threshold:.3f}"]
    )
