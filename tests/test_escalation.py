from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from triage_bench.cli import app
from triage_bench.config import Config
from triage_bench.escalation import (
    NEVER,
    apply_threshold,
    choose_threshold,
    decide,
    selective_curve,
)
from triage_bench.triage import load_threshold, triage_message

from .conftest import FIXTURES

runner = CliRunner()
ALWAYS = ["compromised_card", "request_refund"]


def test_selective_curve_known_values() -> None:
    conf = [0.9, 0.8, 0.8, 0.5]
    correct = [True, True, False, True]
    c = selective_curve(conf, correct)
    # Ties at 0.8 form one cut: thresholds 0.9, 0.8, 0.5.
    assert c["threshold"].tolist() == [0.9, 0.8, 0.5]
    assert c["coverage"].tolist() == [0.25, 0.75, 1.0]
    assert c["accuracy"].tolist() == pytest.approx([1.0, 2 / 3, 0.75])


def test_choose_threshold_max_coverage_meeting_target() -> None:
    conf = [0.9, 0.8, 0.8, 0.5]
    correct = [True, True, False, True]
    assert choose_threshold(conf, correct, 0.75) == 0.5  # 75% at full coverage
    assert choose_threshold(conf, correct, 0.8) == 0.9
    assert choose_threshold([0.9, 0.7], [False, False], 0.5) == NEVER


def test_choose_threshold_non_monotone_curve() -> None:
    # Accuracy dips then recovers: the policy must take the largest coverage that meets it.
    conf = [0.99, 0.95, 0.9, 0.85, 0.8]
    correct = [True, False, True, True, True]
    assert choose_threshold(conf, correct, 0.8) == 0.8  # 4/5 = 0.8 at full coverage


def test_apply_threshold_and_business_framing() -> None:
    conf = np.array([0.9, 0.9, 0.4, 0.95])
    correct = np.array([True, False, True, True])
    o = apply_threshold(conf, correct, 0.5)
    assert (o.n, o.n_auto, o.n_auto_wrong) == (4, 3, 1)
    assert o.coverage == 0.75 and o.accuracy_automated == pytest.approx(2 / 3)
    assert o.per_10k() == {"automated": 7500, "misrouted": 2500, "to_agents": 2500}
    forced = apply_threshold(conf, correct, 0.5, forced=[False, True, False, False])
    assert (forced.n_auto, forced.n_auto_wrong) == (2, 0)
    none = apply_threshold(conf, correct, NEVER)
    assert none.n_auto == 0 and math.isnan(none.accuracy_automated)


def test_hard_rules_override_threshold() -> None:
    auto = decide("card_arrival", 0.99, 0.8, ALWAYS)
    assert auto.automate and "at or above" in auto.reasons[0]
    low = decide("card_arrival", 0.5, 0.8, ALWAYS)
    assert not low.automate and "below threshold 0.800" in low.reasons[0]
    for kwargs, text in [
        ({"vulnerable": True}, "vulnerable"),
        ({"complaint": True}, "complaint"),
    ]:
        d = decide("card_arrival", 0.99, 0.8, ALWAYS, **kwargs)
        assert not d.automate and text in d.reasons[0]
    d = decide("compromised_card", 0.999, 0.1, ALWAYS)
    assert not d.automate and "always-human intent (compromised_card)" in d.reasons
    every = decide("request_refund", 0.1, 0.5, ALWAYS, vulnerable=True, complaint=True)
    assert len(every.reasons) == 4
    assert "never" in decide("card_arrival", 0.9, NEVER, ALWAYS).reasons[0]


def test_escalation_pipeline_on_fixtures(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIAGE_LLM_PROVIDER", "mock")
    monkeypatch.setenv("TRIAGE_LLM_MODEL", "mock")
    assert runner.invoke(app, ["escalation"]).exit_code == 1  # no predictions yet
    for args in (
        ["data", "fetch", "--from-dir", str(FIXTURES / "banking77")],
        ["train"],
        [
            "evaluate",
            "--models",
            "embed_lr",
            "--models",
            "tfidf_lr",
            "--models",
            "llm_fewshot_knn",
            "--no-self-consistency",
        ],
    ):
        r = runner.invoke(app, args)
        assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["escalation", "--target-accuracy", "0.9"])
    assert r.exit_code == 0, r.output
    val = project / "results" / "val"
    thresholds = json.loads((val / "thresholds.json").read_text())
    assert thresholds["target_accuracy"] == 0.9
    assert set(thresholds["thresholds"]) == {
        "tfidf_lr",
        "embed_lr",
        "llm_fewshot_knn",
        "ensemble_agree",
    }
    md = (val / "escalation.md").read_text()
    assert "Recommended policy" in md and "in-sample" in md
    esc = pd.read_csv(val / "escalation.csv")
    assert (esc["coverage_rules"] <= esc["coverage"] + 1e-12).all()
    for fig in ("selective_prediction", "reliability", "cost_vs_accuracy", "confusion_top"):
        assert (val / "figures" / f"{fig}.png").exists()
        assert (val / "figures" / f"{fig}.svg").exists()

    cfg = Config()
    assert load_threshold(cfg) == thresholds["thresholds"]["embed_lr"]
    res = triage_message(cfg, "my card got compromised", threshold=0.0)
    assert res.model == "embed_lr" and len(res.top3) == 3
    r = runner.invoke(app, ["predict", "my card still hasn't arrived"])
    assert r.exit_code == 0 and "Decision:" in r.output


def test_predict_without_threshold(project: Path) -> None:
    runner.invoke(app, ["data", "fetch", "--from-dir", str(FIXTURES / "banking77")])
    runner.invoke(app, ["train", "--model", "embed_lr"])
    r = runner.invoke(app, ["predict", "hello"])
    assert r.exit_code == 1 and "escalation" in r.output


def test_test_split_guard_and_lock(project: Path) -> None:
    from triage_bench.testlock import read_lock

    for args in (
        ["data", "fetch", "--from-dir", str(FIXTURES / "banking77")],
        ["train"],
        ["evaluate"],
    ):
        assert runner.invoke(app, args).exit_code == 0
    r = runner.invoke(app, ["evaluate", "--split", "test"])
    assert r.exit_code == 1
    assert "VALIDATION RESULTS SUMMARY" in r.output and "--yes" in r.output
    assert not (project / "results" / "test_lock.json").exists()

    r = runner.invoke(app, ["evaluate", "--split", "test", "--yes"])
    assert r.exit_code == 0, r.output
    assert "WARNING" not in r.output
    assert len(read_lock(project / "results")["live_test_runs"]) == 1
    assert (project / "results" / "benchmark.md").exists()

    # Replay reproduces without counting as a new test run.
    r = runner.invoke(app, ["--llm-mode", "replay", "evaluate", "--split", "test", "--yes"])
    assert r.exit_code == 0 and "WARNING" not in r.output
    assert len(read_lock(project / "results")["live_test_runs"]) == 1

    r = runner.invoke(app, ["evaluate", "--split", "test", "--yes"])
    assert "WARNING: the test split has already been evaluated live 1 time(s)" in r.output
    assert len(read_lock(project / "results")["live_test_runs"]) == 2
