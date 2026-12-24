from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from triage_bench.cli import app
from triage_bench.verify import _close, compare_csv

runner = CliRunner()


def _invoke(*args: str) -> str:
    r = runner.invoke(app, list(args))
    assert r.exit_code == 0, r.output
    return r.output


@pytest.fixture
def full_run(mock_project: Path) -> Path:
    """The whole pipeline on fixture data with the mock LLM (config points at mock, so replay
    uses the same cache keys)."""
    path = mock_project / "config" / "default.yaml"
    text = path.read_text().replace("provider: claude_code", "provider: mock")
    path.write_text(text.replace("model: haiku", "model: mock"))
    llm = [
        "--models",
        "tfidf_lr",
        "--models",
        "embed_lr",
        "--models",
        "llm_zeroshot",
        "--models",
        "llm_fewshot_knn",
    ]
    _invoke("evaluate", "--split", "val", *llm)
    _invoke("evaluate", "--split", "test", "--llm-sample", "1", *llm, "--yes")
    _invoke("escalation")
    _invoke("replies", "evaluate", "--n", "20")
    _invoke("risk", "evaluate")
    return mock_project


def test_pipeline_report_and_verify(full_run: Path) -> None:
    start = time.perf_counter()
    root = full_run
    # The fixture test run used 1 message per class; tell verify the same.
    cfg = root / "config" / "default.yaml"
    cfg.write_text(cfg.read_text().replace("llm_sample_per_class: 10", "llm_sample_per_class: 1"))
    _invoke("escalation")  # re-derive with the matching sample size

    out = _invoke("report")
    manifest = json.loads((root / "results" / "run_manifest.json").read_text())
    assert manifest["test_split"]["evaluated_once"] is True
    assert manifest["seed"] == 42 and "packages" in manifest
    assert "final_run_total" in manifest["llm_spend_api_equivalent_usd"]
    assert "Wrote" in out

    r = runner.invoke(app, ["verify"])
    assert r.exit_code == 0, r.output
    assert "PASS  benchmark.csv" in r.output and r.output.strip().endswith("PASS")
    assert "SKIP  timing.csv" in r.output

    # Change one number in a committed results file: verify must fail and say where.
    bench = root / "results" / "benchmark.csv"
    df = pd.read_csv(bench)
    df.loc[0, "accuracy"] = df.loc[0, "accuracy"] + 0.001
    df.to_csv(bench, index=False)
    r = runner.invoke(app, ["verify"])
    assert r.exit_code == 1
    assert "FAIL  benchmark.csv" in r.output and "accuracy" in r.output
    assert time.perf_counter() - start < 120


def test_compare_helpers(tmp_path: Path) -> None:
    assert _close(0.1 + 0.2, 0.3) and not _close(0.3, 0.3001)
    assert _close({"a": [1.0, float("nan")]}, {"a": [1.0, float("nan")]})
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    pd.DataFrame({"x": [1.0, 2.0], "y": ["p", "q"]}).to_csv(a, index=False)
    pd.DataFrame({"x": [1.0, 2.5], "y": ["p", "q"]}).to_csv(b, index=False)
    assert "column 'x'" in compare_csv(a, b)
    pd.DataFrame({"z": [1]}).to_csv(b, index=False)
    assert "columns differ" in compare_csv(a, b)
