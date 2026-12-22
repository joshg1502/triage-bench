from __future__ import annotations

import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests" / "fixtures"


@pytest.fixture(autouse=True)
def _no_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never see real keys, and never use a real encoder or provider."""
    for var in ("ANTHROPIC_API_KEY", "OPENAI_COMPATIBLE_API_KEY", "TRIAGE_LLM_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("TRIAGE_ENCODER", "hashing")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A throwaway project root with the real config/ and kb/, and fixture data fetched."""
    root = tmp_path / "proj"
    root.mkdir()
    shutil.copytree(REPO / "config", root / "config")
    if (REPO / "kb").exists():
        shutil.copytree(REPO / "kb", root / "kb")
    (root / "data").mkdir()
    if (REPO / "data" / "intent_descriptions.yaml").exists():
        shutil.copy(REPO / "data" / "intent_descriptions.yaml", root / "data")
    monkeypatch.setenv("TRIAGE_HOME", str(root))
    return root
