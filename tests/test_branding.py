"""No real bank's name or branding anywhere in the repo (PRD §0).

Files that must mention real names in order to enforce this rule are excluded: the
redaction list in `risk/cfpb.py`, the tests that check for names, and PRD.md (the owner's
spec, whose §0 names a bank in the instruction not to use it)."""

from __future__ import annotations

import re
import subprocess

import pytest

from triage_bench.risk.cfpb import REDACTION, redact_institutions

from .conftest import REPO

# Card networks (Visa, Mastercard, American Express) are payment brands that Banking77
# customers ask about and that the intent names themselves use, so they are allowed.
# "Chase" is matched case-sensitively so the verb ("chase it up") is not flagged.
REAL_BANKS = re.compile(
    r"(?i:\b(revolut|monzo|starling bank|barclays|hsbc|lloyds|natwest|santander|halifax|"
    r"metro bank|jp ?morgan|chase bank|wells fargo|bank of america|citibank|capital one|"
    r"paypal|synchrony|navy federal|usaa|td bank|truist|goldman sachs|venmo|cash app|"
    r"zelle|coinbase|western union)\b)|\b(Chase|CHASE|Chime)\b"
)
EXCLUDED = {
    "PRD.md",
    "src/triage_bench/risk/cfpb.py",
    "tests/test_branding.py",
    "tests/test_replies.py",
    "tests/test_risk.py",
}
TEXT_SUFFIXES = {
    ".md",
    ".py",
    ".yaml",
    ".yml",
    ".toml",
    ".csv",
    ".json",
    ".jsonl",
    ".txt",
    ".svg",
    ".cfg",
    ".ini",
    "",
}


def repo_files() -> list[str]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "-co", "--exclude-standard"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [f for f in out.splitlines() if f]


def test_no_real_bank_names_in_repo() -> None:
    hits = []
    for rel in repo_files():
        path = REPO / rel
        if rel in EXCLUDED or not path.is_file() or path.suffix not in TEXT_SUFFIXES:
            continue
        m = REAL_BANKS.search(path.read_text(errors="ignore"))
        if m:
            hits.append(f"{rel}: {m.group(0)!r}")
    assert not hits, "real bank names found:\n" + "\n".join(hits[:20])


def test_redaction() -> None:
    text = "My Wells Fargo card and my chase account; CHASE froze it. Bank of America's fee."
    out = redact_institutions(text)
    assert not REAL_BANKS.search(out) and "chase" not in out.lower()
    assert out.count(REDACTION) == 4
    assert (
        redact_institutions("Acme Lending refused", "ACME LENDING, INC.") == f"{REDACTION} refused"
    )
    assert redact_institutions("I discovered my current balance was blocked") == (
        "I discovered my current balance was blocked"
    )


def test_kb_marked_fictional() -> None:
    for p in sorted((REPO / "kb").glob("*.md")):
        assert "**Fictional.**" in p.read_text(), p.name
