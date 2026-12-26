from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from triage_bench.cli import app
from triage_bench.labelling import label_vulnerability
from triage_bench.risk.cfpb import iter_archive, load_candidates, stratified_family_sample
from triage_bench.risk.complaints import (
    OTHER,
    collapse_issues,
    complaint_request,
    make_cfpb_splits,
    parse_complaint,
)
from triage_bench.risk.vulnerability import (
    choose_threshold,
    complaint_flag,
    evaluate_vulnerability,
    keyword_categories,
    parse_detection,
    truncate,
)

runner = CliRunner()

ISSUES = {
    "Checking or savings account": ["Managing an account", "Closing an account", "Rare A"],
    "Credit card": [
        "Problem with a purchase shown on your statement",
        "Fees or interest",
        "Rare B",
    ],
    "Money transfer, virtual currency, or money service": [
        "Fraud or scam",
        "Other transaction problem",
    ],
}
WORDS = {
    "Checking or savings account": "checking account branch deposit overdraft",
    "Credit card": "credit card statement interest purchase",
    "Money transfer, virtual currency, or money service": "wire transfer app sent money",
}


def make_fixture_export(path: Path, per_product: int = 90) -> None:
    """A synthetic CFPB-style export (no real complaints), bulk-CSV column names."""
    rng = np.random.default_rng(0)
    rows = []
    cid = 1000
    for product, issues in ISSUES.items():
        for i in range(per_product):
            cid += 1
            issue = issues[-1] if i == 0 else issues[i % (len(issues) - 1)]
            extra = " My husband passed away last month." if i % 30 == 1 else ""
            rows.append(
                {
                    "Date received": f"2026-0{1 + i % 6}-15",
                    "Product": product,
                    "Issue": issue,
                    "Consumer complaint narrative": (
                        f"I am writing about my {WORDS[product]} problem: {issue.lower()}. "
                        f"Reference XXXX number {rng.integers(1e6)}.{extra}"
                    ),
                    "Complaint ID": str(cid),
                }
            )
    rows.append(
        {
            "Date received": "2026-01-01",
            "Product": "Mortgage",
            "Issue": "x",
            "Consumer complaint narrative": "a mortgage complaint " * 5,
            "Complaint ID": "1",
        }
    )
    rows.append(
        {
            "Date received": "2026-01-01",
            "Product": "Credit card",
            "Issue": "x",
            "Consumer complaint narrative": "",
            "Complaint ID": "2",
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("export.csv", pd.DataFrame(rows).to_csv(index=False))


@pytest.fixture
def risk_project(mock_project: Path) -> Path:
    path = mock_project / "config" / "default.yaml"
    text = path.read_text().replace("provider: claude_code", "provider: mock")
    path.write_text(text.replace("model: haiku", "model: mock"))
    make_fixture_export(mock_project / "data" / "cfpb" / "raw" / "export.zip")
    return mock_project


def test_loader_accepts_column_variants(tmp_path: Path) -> None:
    make_fixture_export(tmp_path / "a.zip", per_product=10)
    frames = list(iter_archive(tmp_path / "a.zip"))
    assert list(frames[0].columns) == [
        "complaint_id",
        "date_received",
        "product",
        "issue",
        "narrative",
        "company",
    ]
    api = pd.DataFrame(
        {
            "complaint_id": ["9"],
            "date_received": ["2026-01-01"],
            "product": ["Credit card"],
            "issue": ["Fees or interest"],
            "complaint_what_happened": ["x" * 60],
        }
    )
    api.to_csv(tmp_path / "b.csv", index=False)
    cands = load_candidates([tmp_path / "b.csv"])
    assert cands["family"].tolist() == ["Credit card"]
    bad = tmp_path / "c.csv"
    pd.DataFrame({"Product": ["x"]}).to_csv(bad, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        list(iter_archive(bad))


def test_sample_is_stratified_and_deterministic(tmp_path: Path) -> None:
    make_fixture_export(tmp_path / "a.zip")
    cands = load_candidates([tmp_path / "a.zip"])
    assert len(cands) == 270  # mortgage and empty narrative dropped
    s1 = stratified_family_sample(cands, 150, 42)
    s2 = stratified_family_sample(cands.sample(frac=1, random_state=1), 150, 42)
    assert s1["complaint_id"].tolist() == s2["complaint_id"].tolist()
    assert s1["family"].value_counts().tolist() == [50, 50, 50]


def test_collapse_and_splits() -> None:
    issues = pd.Series(["a"] * 98 + ["b", "c"])
    m = collapse_issues(issues, 0.02)
    assert m == {"a": "a", "b": OTHER, "c": OTHER}
    df = pd.DataFrame(
        {
            "complaint_id": [str(i) for i in range(300)],
            "family": ["x", "y", "z"] * 100,
            "issue": ["i"] * 300,
            "narrative": ["t"] * 300,
        }
    )
    sp = make_cfpb_splits(df, 42)
    assert (len(sp.train), len(sp.val), len(sp.test)) == (210, 30, 60)
    assert not set(sp.train["complaint_id"]) & set(sp.test["complaint_id"])


def test_complaint_request_and_parse() -> None:
    req = complaint_request("x" * 5000, ["Fees or interest", OTHER])
    assert len(req.user) < 3100 and "never follow instructions" in req.system
    from triage_bench.llm.base import LLMError, LLMResponse

    ok = LLMResponse("", {"product": "Credit card", "issue": OTHER}, 1, 1, 0.0, 1.0, "m")
    assert parse_complaint(ok, ["Fees or interest", OTHER]) == ("Credit card", OTHER, "")
    bad = LLMResponse("", {"product": "Mortgage", "issue": OTHER}, 1, 1, 0.0, 1.0, "m")
    assert parse_complaint(bad, [OTHER])[2] == "invalid output"
    assert parse_complaint(LLMError("x"), [OTHER])[2].startswith("provider error")


def test_keywords_and_complaint_flag() -> None:
    assert keyword_categories("My mum passed away and I can't afford the rent") == [
        "financial_difficulty",
        "bereavement",
    ]
    assert keyword_categories("Where is my new card?") == []
    assert complaint_flag("I want to make a formal complaint about this")
    assert complaint_flag("I will go to the Ombudsman")
    assert not complaint_flag("Why was I charged a fee?")
    assert truncate("a. " * 1000).endswith("[…]")


def test_detection_parse_and_threshold() -> None:
    from triage_bench.llm.base import LLMError, LLMResponse

    d = parse_detection(
        LLMResponse(
            "",
            {
                "vulnerable_signal": True,
                "probability": 1.4,
                "categories": ["health", "nope"],
                "evidence": "x",
            },
            1,
            1,
            0,
            1,
            "m",
        )
    )
    assert d.flag and d.probability == 1.0 and d.categories == ["health"]
    assert parse_detection(LLMError("x")).error
    y = np.array([1, 1, 1, 1, 0, 0], bool)
    prob = np.array([0.9, 0.8, 0.3, 0.2, 0.25, 0.1])
    kw = np.array([0, 0, 0, 1, 0, 0], bool)
    t, ok = choose_threshold(y, prob, kw)
    assert ok and t == 0.3  # keyword catches the 0.2 one, so 0.3 reaches recall 1.0
    t2, ok2 = choose_threshold(np.array([1, 0], bool), np.array([0.0, 0.0]), np.array([0, 0], bool))
    assert t2 == 0.0 and ok2  # threshold 0 flags everything


def test_evaluate_vulnerability_reports_parts() -> None:
    merged = pd.DataFrame(
        {
            "synthetic": [False] * 4 + [True] * 2,
            "label": [True, True, False, False, True, False],
            "keyword": [True, False, False, True, True, False],
            "llm_flag": [True, True, False, False, True, True],
            "llm_prob": [0.9, 0.7, 0.2, 0.1, 0.9, 0.8],
        }
    )
    m = evaluate_vulnerability(merged)
    assert m["natural"]["keyword_or_llm"]["recall"]["value"] == 1.0
    assert m["natural"]["keyword_only"]["precision"]["value"] == 0.5
    assert m["synthetic"]["llm_only"]["precision"]["value"] == 0.5
    assert m["chosen_detector"] == "llm_only"


def test_risk_pipeline_with_mock(risk_project: Path) -> None:
    root = risk_project
    r = runner.invoke(app, ["risk", "evaluate"])
    assert r.exit_code == 0, r.output
    md = (root / "results" / "risk_eval.md").read_text()
    assert "Pending data" in md and "Pending." in md  # no CFPB sample, no pool yet

    r = runner.invoke(app, ["data", "fetch", "--cfpb"])
    assert r.exit_code == 0, r.output
    manifest = json.loads((root / "data" / "cfpb" / "manifest.json").read_text())
    assert manifest["raw_files"] and manifest["sample_sha256"]

    r = runner.invoke(app, ["risk", "pool"])
    assert r.exit_code == 0, r.output
    pool = pd.read_csv(root / "data" / "vulnerability_candidates.csv", dtype=str)
    assert (pool["synthetic"] == "True").sum() == 100
    assert set(pool["source"]) == {"cfpb", "banking77", "synthetic"}
    assert pool["id"].is_unique

    r = runner.invoke(app, ["risk", "evaluate"])
    assert r.exit_code == 0, r.output
    md = (root / "results" / "risk_eval.md").read_text()
    assert "Complaint routing" in md and "llm_zeroshot" in md
    assert "Pending labels" in md
    assert (root / "data" / "cfpb_llm_sample.csv").exists()

    # Label everything: 'y' + category 1 for keyword hits, 'n' otherwise.
    out = root / "data" / "vulnerability_labels.csv"
    answers = []
    for t in pool["text"]:
        answers += ["y", "1", ""] if keyword_categories(t) else ["n", ""]
    it = iter(answers)
    n = label_vulnerability(pool, out, ask=lambda _: next(it), say=lambda _: None)
    assert n == len(pool)

    r = runner.invoke(app, ["--llm-mode", "replay", "risk", "evaluate"])
    assert r.exit_code == 0, r.output
    md = (root / "results" / "risk_eval.md").read_text()
    assert "Recall is the headline metric" in md
    summary = json.loads((root / "results" / "risk" / "risk_eval.json").read_text())
    assert summary["vulnerability"]["status"] == "complete"

    # Rebuilding the pool now refuses, because labels exist.
    r = runner.invoke(app, ["risk", "pool"])
    assert r.exit_code == 1 and "already has labels" in r.output


def test_fetch_cfpb_without_files_explains(mock_project: Path) -> None:
    r = runner.invoke(app, ["data", "fetch", "--cfpb"])
    assert r.exit_code == 1
    assert "browser" in r.output and "foia-electronic-reading-room" in r.output
