from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from triage_bench.cli import app
from triage_bench.config import Config
from triage_bench.llm.factory import make_client, resolve_provider
from triage_bench.pipeline import build_llm, load_splits

from .conftest import FIXTURES, REPO

runner = CliRunner()

KEY_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"sk-[A-Za-z0-9]{32,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"hf_[A-Za-z0-9]{30,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"(?i)\"(api[_-]?key|authorization|x-api-key)\"\s*:"),
]


def _scan(paths: list[Path]) -> list[str]:
    hits = []
    for p in paths:
        if p.is_file() and p.suffix in {".json", ".jsonl", ".csv", ".md", ".txt", ".yaml", ".svg"}:
            text = p.read_text(errors="ignore")
            hits += [f"{p}: {pat.pattern}" for pat in KEY_PATTERNS if pat.search(text)]
    return hits


@pytest.fixture
def mock_project(project: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("TRIAGE_LLM_PROVIDER", "mock")
    monkeypatch.setenv("TRIAGE_LLM_MODEL", "mock")
    for args in (["data", "fetch", "--from-dir", str(FIXTURES / "banking77")], ["train"]):
        r = runner.invoke(app, args)
        assert r.exit_code == 0, r.output
    return project


def test_resolve_provider(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = Config()
    assert resolve_provider(cfg, "auto") == ("claude_code", "haiku")
    monkeypatch.setenv("TRIAGE_LLM_PROVIDER", "anthropic")
    assert resolve_provider(Config(), "auto") == ("anthropic", "claude-haiku-5-5")
    # Replay ignores the user's .env so the committed cache always matches.
    assert resolve_provider(Config(), "replay") == ("claude_code", "haiku")
    monkeypatch.setenv("TRIAGE_LLM_PROVIDER", "nonsense")
    with pytest.raises(ValueError):
        resolve_provider(Config(), "auto")


def test_fewshot_retriever_only_draws_from_train(mock_project: Path) -> None:
    cfg = Config()
    splits = load_splits(cfg)
    clf = build_llm(cfg, "llm_fewshot_knn", make_client(cfg, "auto"))
    assert clf.retriever is not None
    pool_ids = set(clf.retriever.ids)
    assert pool_ids == set(splits.train["id"])
    assert not pool_ids & set(splits.val["id"]) and not pool_ids & set(splits.test["id"])
    for split in ("val", "test"):
        texts = splits.get(split)["text"].tolist()[:20]
        for examples in clf.retriever.retrieve(texts, 10):
            assert len(examples) == 10
            assert all(eid.startswith("train-") for _, _, eid in examples)


def test_evaluate_val_with_mock_llm(mock_project: Path) -> None:
    r = runner.invoke(
        app,
        [
            "evaluate",
            "--split",
            "val",
            "--models",
            "tfidf_lr",
            "--models",
            "embed_lr",
            "--models",
            "llm_zeroshot",
            "--models",
            "llm_fewshot_knn",
        ],
    )
    assert r.exit_code == 0, r.output
    assert "LLM usage (mock/mock)" in r.output
    out = mock_project / "results" / "val"
    bench = pd.read_csv(out / "benchmark.csv")
    assert set(bench["model"]) == {"tfidf_lr", "embed_lr", "llm_zeroshot", "llm_fewshot_knn"}
    assert bench["sample"].nunique() == 1  # all models on the same (whole) val set
    runs = json.loads((out / "llm_runs.json").read_text())
    assert runs["llm_zeroshot"]["provider"] == "mock"
    assert json.loads((out / "confidence_choice.json").read_text()).keys() == {
        "llm_zeroshot",
        "llm_fewshot_knn",
    }
    assert (out / "self_consistency.md").exists()
    caches = list((mock_project / "results" / "llm_cache").glob("*.jsonl"))
    assert caches

    # Second run in replay mode reproduces the same benchmark without a provider.
    before = (out / "benchmark.csv").read_text()
    r = runner.invoke(
        app,
        [
            "--llm-mode",
            "replay",
            "evaluate",
            "--split",
            "val",
            "--models",
            "llm_zeroshot",
            "--models",
            "tfidf_lr",
            "--models",
            "embed_lr",
            "--models",
            "llm_fewshot_knn",
        ],
    )
    assert r.exit_code != 0  # replay uses config's claude_code/haiku keys: a clean miss
    assert "replay mode: no cached response" in r.output

    r = runner.invoke(
        app,
        [
            "--llm-mode",
            "auto",
            "evaluate",
            "--split",
            "val",
            "--models",
            "llm_zeroshot",
            "--models",
            "tfidf_lr",
            "--models",
            "embed_lr",
            "--models",
            "llm_fewshot_knn",
        ],
    )
    assert r.exit_code == 0, r.output
    assert "0 live calls" in r.output
    after = (out / "benchmark.csv").read_text()
    pick = lambda t: [ln for ln in t.splitlines() if ln.startswith("llm_")]  # noqa: E731
    assert pick(before) == pick(after)
    assert not _scan(list((mock_project / "results").rglob("*")))


def test_real_llm_refuses_without_yes(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real provider never runs unconfirmed, and claude_code fails fast on an API key."""
    runner.invoke(app, ["data", "fetch", "--from-dir", str(FIXTURES / "banking77")])
    runner.invoke(app, ["train"])
    monkeypatch.setattr("shutil.which", lambda *a, **k: "/usr/bin/claude")
    r = runner.invoke(app, ["evaluate", "--split", "val", "--models", "llm_zeroshot"])
    assert r.exit_code == 1
    assert "Re-run with --yes" in r.output and "Rough estimate" in r.output

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-real")
    r = runner.invoke(app, ["evaluate", "--split", "val", "--models", "llm_zeroshot", "--yes"])
    assert r.exit_code == 1
    assert "refuses to run" in r.output and "Rough estimate" not in r.output


def test_unknown_model_rejected(project: Path) -> None:
    r = runner.invoke(app, ["evaluate", "--models", "gpt_magic"])
    assert r.exit_code != 0


def test_committed_results_contain_no_secrets() -> None:
    files = [p for d in ("results", "app") if (REPO / d).exists() for p in (REPO / d).rglob("*")]
    assert not _scan(files)


def test_secret_scanner_detects_keys(tmp_path: Path) -> None:
    f = tmp_path / "leak.jsonl"
    f.write_text('{"response_text": "sk-ant-api03-abcdefghijklmnop"}\n')
    assert _scan([f])
