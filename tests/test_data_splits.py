from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from triage_bench.cli import app
from triage_bench.config import Config
from triage_bench.data import DataNotFoundError, data_hashes, load_banking77, validate_frame
from triage_bench.labels import INTENTS, N_CLASSES, intent_id, intent_name
from triage_bench.splits import make_splits, normalise, stratified_sample

from .conftest import FIXTURES, REPO

runner = CliRunner()


def test_labels() -> None:
    assert N_CLASSES == 77
    assert len(set(INTENTS)) == 77
    assert intent_name(11) == "card_arrival"
    assert intent_id("card_arrival") == 11
    with pytest.raises(KeyError):
        intent_id("not_an_intent")


def test_fetch_from_fixtures_and_load(project: Path) -> None:
    result = runner.invoke(app, ["data", "fetch", "--from-dir", str(FIXTURES / "banking77")])
    assert result.exit_code == 0, result.output
    cfg = Config()
    train, test = load_banking77(cfg.paths.banking77)
    assert len(train) == 308 and len(test) == 154
    assert set(data_hashes(cfg.paths.banking77)) == {"train.parquet", "test.parquet"}


def test_load_missing_data(tmp_path: Path) -> None:
    with pytest.raises(DataNotFoundError, match="data fetch"):
        load_banking77(tmp_path)


def test_validate_frame_rejects_bad_labels() -> None:
    with pytest.raises(ValueError, match="labels"):
        validate_frame(pd.DataFrame({"text": ["a"], "label": [77]}), "x")
    with pytest.raises(ValueError, match="columns"):
        validate_frame(pd.DataFrame({"t": ["a"]}), "x")


def _assert_no_leakage(train: pd.DataFrame, test: pd.DataFrame) -> None:
    splits = make_splits(train, test, 0.1, 42)
    test_norm = set(splits.test["text"].map(normalise))
    assert not test_norm & set(splits.train["text"].map(normalise))
    assert not test_norm & set(splits.val["text"].map(normalise))
    assert not set(splits.train["id"]) & set(splits.val["id"])
    assert len(splits.test) == len(test)  # the official test split is never altered
    assert set(splits.val["label"]) == set(range(N_CLASSES))


def test_no_leakage_fixture() -> None:
    train = pd.read_parquet(FIXTURES / "banking77" / "train.parquet")
    test = pd.read_parquet(FIXTURES / "banking77" / "test.parquet")
    # Plant a near-duplicate of a test text in train: it must be dropped.
    planted = pd.DataFrame({"text": ["  " + test.text[0].upper() + " "], "label": [test.label[0]]})
    splits = make_splits(pd.concat([train, planted], ignore_index=True), test, 0.1, 42)
    assert splits.dropped_overlap == 1
    _assert_no_leakage(train, test)


def test_no_leakage_real_data() -> None:
    src = REPO / "data" / "banking77"
    if not (src / "train.parquet").exists():
        pytest.skip("real Banking77 not fetched")
    train, test = load_banking77(src)
    _assert_no_leakage(train, test)
    splits = make_splits(train, test, 0.1, 42)
    assert splits.dropped_overlap == 7
    assert len(splits.val) == pytest.approx(0.1 * (len(train) - 7), abs=40)


def test_splits_deterministic() -> None:
    train = pd.read_parquet(FIXTURES / "banking77" / "train.parquet")
    test = pd.read_parquet(FIXTURES / "banking77" / "test.parquet")
    a, b = make_splits(train, test, 0.1, 42), make_splits(train, test, 0.1, 42)
    assert a.val["id"].tolist() == b.val["id"].tolist()
    assert make_splits(train, test, 0.1, 1).val["id"].tolist() != a.val["id"].tolist()
    with pytest.raises(ValueError):
        a.get("dev")


def test_stratified_sample() -> None:
    test = pd.read_parquet(FIXTURES / "banking77" / "test.parquet")
    s = stratified_sample(test, 1, 42)
    assert len(s) == 77 and s["label"].value_counts().max() == 1
    assert stratified_sample(test, 1, 42).equals(s)


def test_config_reads(project: Path) -> None:
    cfg = Config()
    assert cfg.seed == 42
    assert cfg.get("eval.bootstrap_resamples") == 1000
    assert cfg.get("missing.key", "d") == "d"
    assert "compromised_card" in cfg.always_human
    assert cfg.secrets.anthropic_api_key is None


def test_env_file_secret_is_hidden(project: Path) -> None:
    (project / ".env").write_text("ANTHROPIC_API_KEY=sk-ant-test-123\n")
    key = Config().secrets.anthropic_api_key
    assert key is not None and "sk-ant" not in repr(key)
    assert key.get_secret_value() == "sk-ant-test-123"


def test_gitignore_protects_env() -> None:
    lines = (REPO / ".gitignore").read_text().splitlines()
    assert ".env" in lines
    assert (REPO / ".env.example").exists()
