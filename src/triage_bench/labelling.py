"""Terminal labelling helpers shared by ``scripts/review_replies.py`` and
``scripts/label_vulnerability.py``.

Both tools are resumable: labels are appended to a CSV after every item, and items that
already have a label are skipped. Input and output functions are injectable for tests.
"""

from __future__ import annotations

import csv
import textwrap
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

Ask = Callable[[str], str]
Say = Callable[[str], None]


class Quit(Exception):
    pass


def ask_choice(ask: Ask, prompt: str, choices: Sequence[str]) -> str:
    """Ask until the answer is one of ``choices`` (case-insensitive). 'q' quits."""
    allowed = [c.lower() for c in choices]
    while True:
        ans = ask(f"{prompt} [{'/'.join(choices)}/q] ").strip().lower()
        if ans == "q":
            raise Quit
        if ans in allowed:
            return ans


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return set(pd.read_csv(path, dtype=str)["id"].dropna())


def append_row(path: Path, columns: Sequence[str], row: dict[str, str]) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns))
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in columns})


def wrap(text: str, indent: str = "  ") -> str:
    return "\n".join(
        textwrap.fill(p, width=88, initial_indent=indent, subsequent_indent=indent)
        for p in str(text).split("\n")
        if p.strip()
    )


# --------------------------------------------------------------------- reply review

REVIEW_COLUMNS = ["id", "human_policy_invention", "human_grounded", "notes"]


def review_replies(
    drafts: pd.DataFrame,
    ids: Sequence[str],
    kb_bodies: dict[str, str],
    out: Path,
    ask: Ask = input,
    say: Say = print,
) -> int:
    """Show each draft with the articles it cited (not the judge's verdict) and record labels.
    Returns the number of new labels written."""
    have = done_ids(out)
    todo = [i for i in ids if i not in have]
    rows = drafts.set_index("id")
    say(f"{len(ids) - len(todo)} of {len(ids)} already labelled. 'q' saves and quits.\n")
    written = 0
    try:
        for n, i in enumerate(todo, 1):
            r = rows.loc[i]
            cited = [c for c in str(r["cited_ids"] or "").split() if c in kb_bodies]
            say("=" * 88)
            say(f"[{n}/{len(todo)}] {i}\nCustomer message:\n{wrap(str(r['text']))}\n")
            say(f"Draft reply:\n{wrap(str(r['reply']))}\n")
            if cited:
                for c in cited:
                    say(f"Cited article {c}:\n{wrap(kb_bodies[c], '    ')}\n")
            else:
                say("(The reply cites no articles.)\n")
            inv = ask_choice(
                ask,
                "Does the reply state any fee, limit, timing, procedure or promise that the "
                "cited articles do NOT support?",
                ["y", "n"],
            )
            grounded = ask_choice(ask, "Is every factual claim supported?", ["y", "n"])
            notes = ask("Notes (optional): ").strip()
            append_row(
                out,
                REVIEW_COLUMNS,
                {
                    "id": i,
                    "human_policy_invention": "yes" if inv == "y" else "no",
                    "human_grounded": "yes" if grounded == "y" else "no",
                    "notes": notes,
                },
            )
            written += 1
    except (Quit, EOFError, KeyboardInterrupt):
        say("\nSaved. Run again to continue.")
    return written


# --------------------------------------------------------------------- vulnerability labels

VULN_COLUMNS = ["id", "vulnerable_signal", "category", "notes"]
VULN_CATEGORIES = [
    "financial_difficulty",
    "bereavement",
    "health",
    "coercion_scam",
    "capability_language",
]


def label_vulnerability(pool: pd.DataFrame, out: Path, ask: Ask = input, say: Say = print) -> int:
    """Show each candidate (source and keyword hints hidden, so they can't bias the label)
    and record yes/no plus an optional category. Returns the number of new labels."""
    have = done_ids(out)
    todo = pool[~pool["id"].isin(have)]
    say(
        f"{len(pool) - len(todo)} of {len(pool)} already labelled. 'q' saves and quits.\n"
        "Label 'y' if a careful agent would want a person to handle this message because the "
        "customer may be in vulnerable circumstances.\n"
    )
    cats = "  ".join(f"{i}={c}" for i, c in enumerate(VULN_CATEGORIES, 1))
    written = 0
    try:
        for n, r in enumerate(todo.itertuples(), 1):
            say("=" * 88)
            say(f"[{n}/{len(todo)}] {r.id}\n{wrap(str(r.text))}\n")
            ans = ask_choice(ask, "Vulnerability signal?", ["y", "n"])
            cat = ""
            if ans == "y":
                say(cats)
                pick = ask_choice(ask, "Category (blank for none)", ["", *map(str, range(1, 6))])
                cat = VULN_CATEGORIES[int(pick) - 1] if pick else ""
            notes = ask("Notes (optional): ").strip()
            append_row(
                out,
                VULN_COLUMNS,
                {
                    "id": str(r.id),
                    "vulnerable_signal": "yes" if ans == "y" else "no",
                    "category": cat,
                    "notes": notes,
                },
            )
            written += 1
    except (Quit, EOFError, KeyboardInterrupt):
        say("\nSaved. Run again to continue.")
    return written
