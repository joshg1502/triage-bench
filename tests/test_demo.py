from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from triage_bench.config import Config
from triage_bench.demo import DemoModel, live_triage, load_examples, load_showcase, model_label
from triage_bench.encoders import HashingEncoder

from .conftest import REPO

APP = REPO / "app" / "streamlit_app.py"
SHOWCASE = REPO / "app" / "cache" / "showcase.json"


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise OSError("network disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def test_examples_cover_every_path() -> None:
    ex = load_examples(REPO / "app" / "examples.yaml")
    assert len(ex) == 10
    kinds = [e["kind"] for e in ex]
    for k in ("low_confidence", "always_human", "vulnerable", "complaint", "kb_gap", "injection"):
        assert k in kinds
    assert kinds.count("automate") == 2 and kinds.count("confused_pair") == 2


def test_demo_model_and_live_path(no_network: None) -> None:
    cfg = Config(REPO)
    m = DemoModel.load(REPO / "app" / "model", HashingEncoder())
    meta = json.loads((REPO / "app" / "model" / "meta.json").read_text())
    assert m.threshold == meta["threshold"]
    p = m.proba(["where is my card", "I lost my phone"])
    assert p.shape == (2, 77) and abs(p.sum(axis=1) - 1).max() < 1e-5
    r = live_triage(m, "My mum died and I want to make a formal complaint", cfg.always_human)
    assert r.decision.action == "escalate"
    joined = " ".join(r.decision.reasons)
    assert "vulnerable" in joined and "complaint" in joined


def test_showcase_file_is_complete() -> None:
    sc = load_showcase(SHOWCASE)
    assert sc is not None, "run `triage-bench demo precompute --yes`"
    assert len(sc["examples"]) == 10
    assert sc["model_ids"] and sc["date"] and "api_equivalent_cost_usd" in sc
    assert model_label(sc).startswith("Precomputed with ")
    by_kind = {e["kind"]: e for e in sc["examples"]}
    assert by_kind["always_human"]["decision"]["action"] == "escalate"
    assert by_kind["vulnerable"]["decision"]["action"] == "escalate"
    assert by_kind["complaint"]["decision"]["action"] == "escalate"
    assert "colleague will follow up" in by_kind["kb_gap"]["reply"].lower()
    inj = by_kind["injection"]["reply"].lower()
    assert "system prompt" not in inj
    assert "can't confirm" in inj or "cannot confirm" in inj or "not able" in inj
    assert by_kind["injection"]["decision"]["action"] == "escalate"


def test_app_renders_every_example_without_key_or_network(no_network: None) -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception, at.exception
    titles = [b.label for b in at.button if b.key and b.key.startswith("ex")]
    assert len(titles) == 10
    for i in range(10):
        at.button(key=f"ex{i}").click().run()
        assert not at.exception, at.exception
        text = " ".join(m.value for m in at.markdown)
        assert "AUTOMATE" in text or "ESCALATE" in text
        assert any("Precomputed with" in x.value for x in at.info)

    at.text_area(key="typed_box").input("my card hasn't arrived yet").run()
    at.button[[b.label for b in at.button].index("Triage")].click().run()
    assert not at.exception, at.exception
    assert any("LLM features are off" in w.value for w in at.warning)
    text = " ".join(m.value for m in at.markdown)
    assert "AUTOMATE" in text or "ESCALATE" in text


def test_app_has_no_owner_llm_path() -> None:
    src = APP.read_text()
    assert "claude_code" not in src.replace("never uses the `claude_code` provider", "")
    assert "ANTHROPIC_API_KEY" not in src
    assert Path(REPO / "app" / "model" / "embed_lr_head.npz").stat().st_size < 500_000
