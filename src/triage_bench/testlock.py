"""The test split is used once. Every live test evaluation is recorded in a lock file.

``results/test_lock.json`` lists each live (non-replay) test run with its time, git commit
and models. A second live run warns loudly. Replay runs and ``verify`` reproduce the
recorded run without making new choices, so they are not recorded.
"""

from __future__ import annotations

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LOUD = "!" * 78


def git_commit(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def lock_path(results_dir: Path) -> Path:
    return results_dir / "test_lock.json"


def read_lock(results_dir: Path) -> dict[str, Any]:
    p = lock_path(results_dir)
    lock: dict[str, Any] = json.loads(p.read_text()) if p.exists() else {"live_test_runs": []}
    return lock


def retest_warning(results_dir: Path) -> str | None:
    runs = read_lock(results_dir)["live_test_runs"]
    if not runs:
        return None
    first = runs[0]
    return (
        f"{LOUD}\nWARNING: the test split has already been evaluated live "
        f"{len(runs)} time(s), first on {first['timestamp']} (commit {first['git_commit'][:10]}).\n"
        "Re-running it after looking at test results turns the test set into a tuning set and\n"
        "invalidates the final numbers. Use --llm-mode replay (or `triage-bench verify`) to\n"
        f"reproduce the recorded run instead. This run will be recorded in the lock file.\n{LOUD}"
    )


def record_test_run(results_dir: Path, root: Path, models: list[str], llm_mode: str) -> None:
    lock = read_lock(results_dir)
    lock["live_test_runs"].append(
        {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(root),
            "models": models,
            "llm_mode": llm_mode,
        }
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    lock_path(results_dir).write_text(json.dumps(lock, indent=2) + "\n")
