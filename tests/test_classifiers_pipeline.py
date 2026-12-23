from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from triage_bench.classifiers.base import IntentClassifier
from triage_bench.classifiers.embed_lr import EmbedLR
from triage_bench.classifiers.tfidf_lr import TfidfLR
from triage_bench.cli import app
from triage_bench.config import Config
from triage_bench.encoders import HashingEncoder, SentenceTransformerEncoder, get_encoder
from triage_bench.pipeline import load_local, load_splits, read_predictions

from .conftest import FIXTURES

runner = CliRunner()


def _fixture_xy() -> tuple[list[str], list[int]]:
    df = pd.read_parquet(FIXTURES / "banking77" / "train.parquet")
    return df["text"].tolist(), df["label"].tolist()


@pytest.mark.parametrize("make", [lambda: TfidfLR(C=10), lambda: EmbedLR(HashingEncoder(), C=10)])
def test_classifier_contract(make: object) -> None:
    x, y = _fixture_xy()
    clf = make()  # type: ignore[operator]
    assert isinstance(clf, IntentClassifier)
    with pytest.raises(RuntimeError):
        clf.predict(["x"])
    clf.fit(x, y)
    preds = clf.predict(x[:20])
    assert len(preds) == 20
    for p in preds:
        assert 0.0 <= p.confidence <= 1.0
        assert len(p.top3) == 3 and p.top3[0][0] == p.label
        assert p.top3[0][1] >= p.top3[1][1] >= p.top3[2][1]
        assert p.cost_usd == 0.0 and p.latency_ms >= 0
    # Fits its own training data reasonably well.
    assert sum(p.label == t for p, t in zip(clf.predict(x), y, strict=True)) / len(y) > 0.5


def test_get_encoder_selection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert isinstance(get_encoder("any", None), HashingEncoder)
    monkeypatch.setenv("TRIAGE_ENCODER", "sentence-transformers")
    enc = get_encoder("some/model", tmp_path)
    assert isinstance(enc, SentenceTransformerEncoder)


def test_sentence_transformer_cache(tmp_path: Path) -> None:
    """The disk cache is used without loading the real model."""
    import numpy as np

    calls: list[list[str]] = []

    class Fake(SentenceTransformerEncoder):
        def _encode_raw(self, texts: list[str]) -> np.ndarray:  # type: ignore[override]
            calls.append(texts)
            return np.ones((len(texts), 4), dtype=np.float32) * len(calls)

    enc = Fake("fake/model", tmp_path)
    first = enc.encode(["a", "b", "a"])
    assert first.shape == (3, 4) and calls == [["a", "b"]]
    enc.encode(["b", "c"])
    assert calls[-1] == ["c"]
    enc2 = Fake("fake/model", tmp_path)  # reloads from disk
    enc2.encode(["a", "b", "c"])
    assert len(calls) == 2
    enc2.encode(["a"], use_cache=False)
    assert len(calls) == 3


def test_train_and_evaluate_val_on_fixtures(project: Path) -> None:
    r = runner.invoke(app, ["data", "fetch", "--from-dir", str(FIXTURES / "banking77")])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["train"])
    assert r.exit_code == 0, r.output
    assert (project / "models" / "tfidf_lr.joblib").exists()
    assert (project / "results" / "val" / "tuning.csv").exists()

    r = runner.invoke(app, ["evaluate", "--split", "val"])
    assert r.exit_code == 0, r.output
    out = project / "results" / "val"
    for f in ["benchmark.csv", "benchmark.md", "mcnemar.md", "error_analysis.md", "timing.csv"]:
        assert (out / f).exists(), f
    bench = pd.read_csv(out / "benchmark.csv")
    assert set(bench["model"]) == {"tfidf_lr", "embed_lr"}
    assert (bench["accuracy_lo"] <= bench["accuracy"]).all()

    cfg = Config()
    preds = read_predictions(cfg, "val", "embed_lr")
    assert preds["id"].tolist() == load_splits(cfg).val["id"].tolist()
    assert isinstance(load_local(cfg, "embed_lr"), EmbedLR)


def test_cli_guards(project: Path) -> None:
    assert runner.invoke(app, ["train", "--model", "llm_zeroshot"]).exit_code != 0
    assert runner.invoke(app, ["evaluate", "--split", "dev"]).exit_code != 0
    with pytest.raises(FileNotFoundError):
        load_local(Config(), "tfidf_lr")
