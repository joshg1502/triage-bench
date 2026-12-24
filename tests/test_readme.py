"""Every number in the README must come from results/. The headline and tables are generated
by `triage-bench report`; these tests fail if the README drifts from the results files."""

from __future__ import annotations

import re

import pandas as pd
import pytest

from triage_bench.config import Config
from triage_bench.report import (
    ab_block,
    headline,
    headline_paragraph,
    replies_block,
    results_table,
    risk_block,
)

from .conftest import REPO

README = (REPO / "README.md").read_text()
needs_results = pytest.mark.skipif(
    not (REPO / "results" / "recommendation.json").exists(), reason="no committed results"
)


def block(name: str) -> str:
    m = re.search(rf"<!-- results:{name} -->\n(.*?)\n<!-- /results:{name} -->", README, re.S)
    assert m, f"README has no {name} block"
    return m.group(1)


@needs_results
def test_readme_blocks_match_results() -> None:
    cfg = Config(REPO)
    assert block("headline") == headline_paragraph(cfg)
    assert block("benchmark") == results_table(cfg)
    assert block("replies") == replies_block(cfg)
    assert block("risk") == risk_block(cfg)
    assert block("ab") == ab_block(cfg)


@needs_results
def test_headline_numbers_parse_against_benchmark_csv() -> None:
    """Parse the numbers out of the headline text and check them against the CSVs."""
    text = block("headline")
    bench = pd.read_csv(REPO / "results" / "benchmark.csv")
    m = bench[bench["sample"].str.startswith("matched")].set_index("model")
    acc = re.search(r"\(([\d.]+)% against ([\d.]+)% on the same 770", text)
    assert acc
    assert float(acc.group(1)) == round(100 * m.loc["llm_fewshot_knn", "accuracy"], 1)
    assert float(acc.group(2)) == round(100 * m.loc["embed_lr", "accuracy"], 1)
    cost = re.search(r"\$([\d.]+) per 1,000 messages", text)
    assert cost and float(cost.group(1)) == round(m.loc["llm_fewshot_knn", "cost_per_1000_usd"], 2)
    esc = pd.read_csv(REPO / "results" / "escalation.csv").set_index("model")
    h = headline(Config(REPO))
    cov = re.search(r"automates \*\*([\d.]+)%\*\*", text)
    assert cov and float(cov.group(1)) == round(100 * esc.loc[h["policy"], "coverage"], 1)
    mis = re.search(r"\*\*(\d+) misroutes per 10,000\*\*", text)
    assert mis and int(mis.group(1)) == round(esc.loc[h["policy"], "misrouted_per_10k"])


def test_readme_has_memo_sections_in_order() -> None:
    heads = [h for h in re.findall(r"^## (.+)$", README, re.M)]
    order = [
        "Summary",
        "The decision and the metric",
        "Results",
        "What I'd ship first, and what I wouldn't",
        "Risks and mitigations",
        "What I'd do next",
        "Reproducing this work",
        "Data credits and licences",
    ]
    assert heads == order
