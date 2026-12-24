"""Hand-label 30 drafted replies so the LLM judge can be checked against a person.

Usage:  uv run python scripts/review_replies.py

Shows each reply with the KB articles it cited. The judge's verdict is hidden so it can't
bias you. Labels go to data/reply_review_labels.csv (committed). You can quit at any time
with 'q' and resume later. Then run `uv run triage-bench replies evaluate` (it replays the
cache, so it costs nothing) to report Cohen's kappa.
"""

from __future__ import annotations

import sys

import pandas as pd

from triage_bench.config import Config
from triage_bench.labelling import review_replies
from triage_bench.replies_eval import review_ids
from triage_bench.reply import load_kb


def main() -> int:
    cfg = Config()
    drafts_path = cfg.results_dir / "val" / "replies" / "drafts.csv"
    if not drafts_path.exists():
        print(f"No drafts at {drafts_path}. Run `triage-bench replies evaluate` first.")
        return 1
    drafts = pd.read_csv(drafts_path, dtype={"cited_ids": str}, keep_default_na=False)
    kb = {a.id: a.body for a in load_kb(cfg.paths.kb)}
    out = cfg.paths.data / "reply_review_labels.csv"
    n = review_replies(drafts, review_ids(drafts), kb, out)
    print(f"Wrote {n} new labels to {out}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
