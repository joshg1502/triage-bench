"""triage-bench demo: AI triage for a fictional bank's support inbox.

Run locally:  uv run streamlit run app/streamlit_app.py

It works with no API key. Typed messages use the free path (the `embed_lr` classifier plus
keyword checks). Example buttons load results the owner precomputed once with the full LLM
pipeline. A visitor may paste their own Anthropic key to draft replies live; it is held in
this browser session's memory only, never logged or written to disk, and sent only to the
provider. The hosted demo has no key configured and never uses the `claude_code` provider.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # allow running without installing the package
    sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("TRIAGE_HOME", str(ROOT))

from triage_bench.config import Config  # noqa: E402
from triage_bench.demo import (  # noqa: E402
    SHOWCASE_FILE,
    DemoModel,
    LiveResult,
    live_triage,
    load_showcase,
    model_label,
)
from triage_bench.encoders import get_encoder  # noqa: E402

DEMO_MODEL = "claude-haiku-5-5"


@st.cache_resource(show_spinner="Loading the classifier (first run downloads the encoder)…")
def load_resources() -> tuple[Config, DemoModel, dict[str, Any] | None]:
    cfg = Config(ROOT)
    meta_dir = ROOT / "app" / "model"
    import json

    meta = json.loads((meta_dir / "meta.json").read_text())
    encoder = get_encoder(meta["encoder"], None)
    model = DemoModel.load(meta_dir, encoder)
    showcase = load_showcase(ROOT / "app" / "cache" / SHOWCASE_FILE)
    return cfg, model, showcase


def decision_badge(action: str) -> str:
    return "🟢 **AUTOMATE**" if action == "automate" else "🟠 **ESCALATE TO AN AGENT**"


def render_decision(action: str, reasons: list[str]) -> None:
    st.markdown(decision_badge(action))
    for r in reasons:
        st.markdown(f"- {r}")


def render_top3(top3: list[tuple[str, float]] | list[list[Any]]) -> None:
    st.table(
        {"intent": [str(t[0]) for t in top3], "confidence": [f"{float(t[1]):.3f}" for t in top3]}
    )


def render_live(res: LiveResult) -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Predicted intent", res.intent)
        st.metric("Confidence", f"{res.confidence:.3f}", help=f"Threshold {res.threshold:.3f}")
        render_top3(res.top3)
    with c2:
        render_decision(res.decision.action, res.decision.reasons)
        st.caption(
            "Vulnerability keywords: "
            + (", ".join(res.vulnerability_keywords) or "none")
            + f" · Complaint keywords: {'yes' if res.complaint else 'no'}"
        )


def render_showcase(item: dict[str, Any], label: str) -> None:
    st.info(label)
    st.markdown(f"> {item['message']}")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Predicted intent (few-shot LLM)", item["intent"])
        st.metric(
            "Confidence", f"{item['confidence']:.2f}", help=f"Threshold {item['threshold']:.2f}"
        )
        render_top3(item["top3"])
    with c2:
        render_decision(item["decision"]["action"], item["decision"]["reasons"])
        v = item["vulnerability_llm"]
        st.caption(
            f"Vulnerability: keywords {', '.join(item['vulnerability_keywords']) or 'none'}; "
            f"LLM {'flag' if v['flag'] else 'no flag'} (p={v['probability']:.2f})"
        )
    st.markdown("**Draft reply for the agent**")
    st.markdown(item["reply"] or "_(no draft)_")
    st.caption("Cites: " + (", ".join(item["cited_ids"]) or "no articles"))


def draft_with_visitor_key(cfg: Config, key: str, message: str, intent: str) -> str:
    """Draft a reply with the visitor's own key. Nothing is cached or written to disk."""
    from triage_bench.llm.anthropic import AnthropicProvider
    from triage_bench.pipeline import encoder_for
    from triage_bench.reply import KBRetriever, load_kb, parse_draft, reply_request

    kb = load_kb(cfg.paths.kb)
    arts = [a for a, _ in KBRetriever(kb, encoder_for(cfg)).retrieve([message], 3)[0]]
    provider = AnthropicProvider(DEMO_MODEL, key, cfg.prices)
    draft = parse_draft(provider.complete(reply_request(message, intent, arts)), arts)
    if draft.error:
        return f"_Could not draft a reply: {draft.error}_"
    return f"{draft.reply}\n\n_Cites: {', '.join(draft.cited_ids) or 'no articles'}_"


def main() -> None:
    st.set_page_config(page_title="triage-bench: Northbank support triage", layout="wide")
    st.title("Northbank support triage")
    st.caption(
        "Northbank is a fictional bank. This is a measured triage copilot: it predicts the "
        "customer's intent, decides whether to automate or hand to an agent, and says why."
    )
    cfg, model, showcase = load_resources()
    tab_try, tab_results = st.tabs(["Try it", "Results"])

    with tab_try:
        if showcase:
            st.subheader("Examples")
            cols = st.columns(5)
            for i, item in enumerate(showcase["examples"]):
                if cols[i % 5].button(item["title"], key=f"ex{i}"):
                    st.session_state["example"] = i
                    st.session_state.pop("typed", None)
        st.subheader("Or type a customer message")
        typed = st.text_area("Customer message", key="typed_box", height=90)
        if st.button("Triage", type="primary") and typed.strip():
            st.session_state["typed"] = typed.strip()
            st.session_state.pop("example", None)

        with st.expander("Use your own Anthropic API key (optional)"):
            st.text_input(
                "API key",
                type="password",
                key="visitor_key",
                help="Held in this session's memory only. Never logged or stored.",
            )

        if "example" in st.session_state and showcase:
            render_showcase(
                showcase["examples"][st.session_state["example"]], model_label(showcase)
            )
        elif "typed" in st.session_state:
            msg = st.session_state["typed"]
            res = live_triage(model, msg, cfg.always_human)
            render_live(res)
            key = st.session_state.get("visitor_key", "")
            if key:
                with st.spinner("Drafting with your key…"):
                    st.markdown(draft_with_visitor_key(cfg, key, msg, res.intent))
            else:
                st.warning(
                    "LLM features are off: no API key is set. This result uses the free "
                    "embed_lr classifier and keyword checks. Example buttons show cached "
                    "results from the full LLM pipeline."
                )

    with tab_results:
        bench = cfg.results_dir / "benchmark.md"
        if bench.exists():
            st.markdown(bench.read_text())
        fig = cfg.results_dir / "figures" / "selective_prediction.png"
        if fig.exists():
            st.image(str(fig), caption="Accuracy on automated messages against coverage (test)")
        esc = cfg.results_dir / "escalation.md"
        if esc.exists():
            with st.expander("Escalation policy"):
                st.markdown(esc.read_text())


if __name__ == "__main__":
    main()
