"""``triage-bench verify``: rebuild every result from data and the committed LLM cache, then
diff against the committed ``results/``.

Everything runs in replay mode into a temporary results directory: local models are
retrained, LLM predictions are replayed from ``results/llm_cache``, and every report is
recomputed. Two inputs are copied rather than recomputed, because they are measurements of
the machine, not results: ``timing.csv`` and the per-message ``latency_ms`` of local models.
Figures are not compared (their CSVs are). Archived records of earlier exploration
(``val/prompt_tuning``, ``val/model_selection``) are listed as SKIP.

Without the CFPB archive (it cannot be downloaded by script; DECISIONS.md D16), the CFPB
baselines cannot be retrained: the complaint-LLM rows are still replayed from the committed
500-row sample and checked, and the files that need the baselines are listed as SKIP.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from triage_bench.config import Config

ARCHIVED = ("val/prompt_tuning/", "val/model_selection/")
MEASURED = ("timing.csv", "val/timing.csv")
NOT_COMPARED_PREFIX = ("llm_cache/", "figures/", "val/figures/")
NOT_COMPARED = ("run_manifest.json", "test_lock.json")
CFPB_BASELINE_FILES = (
    "risk_eval.md",
    "risk/risk_eval.json",
    "risk/complaints.csv",
    "risk/complaints_tuning.csv",
    "risk/issue_mapping.csv",
)
FLOAT_TOL = 1e-9
# The cache stores LLM latency rounded to 0.1 ms, while the live run wrote the unrounded
# value, so replayed latencies (and their means) can differ by up to 0.05 ms.
LATENCY_TOL = 0.05


@dataclass
class Line:
    status: str  # PASS, FAIL, SKIP
    path: str
    note: str = ""

    def __str__(self) -> str:
        return f"{self.status:<4}  {self.path}" + (f"  ({self.note})" if self.note else "")


# --------------------------------------------------------------------- comparison


def _close(a: Any, b: Any, tol: float = FLOAT_TOL) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            fa, fb = float(a), float(b)
        except (TypeError, ValueError):
            return bool(a == b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        return math.isclose(fa, fb, rel_tol=FLOAT_TOL, abs_tol=tol)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k], _tol_for(k)) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _tol_for(name: Any) -> float:
    return LATENCY_TOL if "latency" in str(name) else FLOAT_TOL


def _first_json_diff(a: Any, b: Any, path: str = "") -> str:
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return f"{path or 'top level'}: keys differ {sorted(set(a) ^ set(b))[:5]}"
        for k in a:
            if not _close(a[k], b[k], _tol_for(k)):
                return _first_json_diff(a[k], b[k], f"{path}.{k}" if path else str(k))
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            if not _close(x, y):
                return _first_json_diff(x, y, f"{path}[{i}]")
    return f"{path}: {str(a)[:50]!r} vs {str(b)[:50]!r}"


def compare_csv(a: Path, b: Path) -> str:
    x = pd.read_csv(a, keep_default_na=False)
    y = pd.read_csv(b, keep_default_na=False)
    if list(x.columns) != list(y.columns):
        return f"columns differ: {sorted(set(x.columns) ^ set(y.columns))[:5]}"
    if len(x) != len(y):
        return f"{len(x)} rows committed, {len(y)} rebuilt"
    for col in x.columns:
        xs, ys = x[col].tolist(), y[col].tolist()
        for i, (u, v) in enumerate(zip(xs, ys, strict=True)):
            if not _close(u, v, _tol_for(col)):
                return f"first difference: row {i}, column {col!r}: {u!r} vs {v!r}"
    return ""


def compare_file(a: Path, b: Path) -> str:
    if not b.exists():
        return "not rebuilt"
    if a.suffix == ".csv":
        return compare_csv(a, b)
    if a.suffix == ".json":
        ja, jb = json.loads(a.read_text()), json.loads(b.read_text())
        return "" if _close(ja, jb) else _first_json_diff(ja, jb)
    if a.read_bytes() == b.read_bytes():
        return ""
    la, lb = a.read_text().splitlines(), b.read_text().splitlines()
    for i, (u, v) in enumerate(zip(la, lb, strict=False)):
        if u != v:
            return f"line {i + 1} differs: {u[:60]!r} vs {v[:60]!r}"
    return f"{len(la)} lines committed, {len(lb)} rebuilt"


def diff_results(committed: Path, rebuilt: Path, cfpb_present: bool) -> list[Line]:
    lines = []
    for p in sorted(committed.rglob("*")):
        if not p.is_file() or p.name == ".DS_Store":
            continue
        rel = p.relative_to(committed).as_posix()
        if rel.startswith(NOT_COMPARED_PREFIX) or rel in NOT_COMPARED:
            continue
        if rel.startswith(ARCHIVED):
            lines.append(Line("SKIP", rel, "archived record of earlier exploration"))
            continue
        if rel in MEASURED:
            lines.append(Line("SKIP", rel, "machine timing, copied not recomputed"))
            continue
        if not cfpb_present and rel in CFPB_BASELINE_FILES:
            lines.append(Line("SKIP", rel, "needs the CFPB archive to retrain baselines"))
            continue
        problem = compare_file(p, rebuilt / rel)
        lines.append(Line("FAIL" if problem else "PASS", rel, problem))
    return lines


# --------------------------------------------------------------------- rebuild


def _copy(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    elif src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _patch_latency(committed: Path, rebuilt: Path) -> None:
    """Local-model latencies are machine measurements: reuse the committed ones."""
    if not committed.exists() or not rebuilt.exists():
        return
    old = pd.read_csv(committed, keep_default_na=False)[["id", "latency_ms"]]
    new = pd.read_csv(rebuilt, keep_default_na=False, na_values=[""], dtype={"error": str})
    new["error"] = new["error"].fillna("")
    new = new.drop(columns="latency_ms").merge(old, on="id", how="left")
    cols = pd.read_csv(committed, nrows=0).columns
    new[list(cols)].to_csv(rebuilt, index=False)


def rebuild(cfg: Config, tcfg: Config, log: Callable[[str], None]) -> bool:
    """Regenerate results into ``tcfg.results_dir``. Returns whether the CFPB sample exists."""
    from triage_bench.escalation_analysis import run_escalation
    from triage_bench.llm.factory import make_client
    from triage_bench.pipeline import (
        LLM_MODELS,
        LOCAL_MODELS,
        llm_sample_ids,
        predict_llm,
        predict_local,
        read_llm_runs,
        self_consistency_study,
        summarise,
        train_local,
    )
    from triage_bench.replies_eval import run_replies
    from triage_bench.replies_eval import write_outputs as write_replies
    from triage_bench.risk.run import run_risk

    src, dst = cfg.results_dir, tcfg.results_dir
    _copy(src / "llm_cache", dst / "llm_cache")
    for rel in (*ARCHIVED, *MEASURED, "test_lock.json"):
        _copy(src / rel, dst / rel)

    log("Retraining local models…")
    train_local(tcfg, list(LOCAL_MODELS), log=lambda _: None)
    client = make_client(tcfg, "replay", run_id="verify")
    client.misses_as_failures = True
    run = client.complete_many
    val_llm = [m for m in LLM_MODELS if m in read_llm_runs(cfg, "val")]
    test_llm = [m for m in LLM_MODELS if m in read_llm_runs(cfg, "test")]
    for split, llm in (("val", val_llm), ("test", test_llm)):
        log(f"Rebuilding {split} predictions (LLMs replayed from the cache)…")
        predict_local(tcfg, split, list(LOCAL_MODELS), log=lambda _: None)
        sd = "" if split == "test" else "val/"
        for m in LOCAL_MODELS:
            _patch_latency(src / f"{sd}predictions/{m}.csv", dst / f"{sd}predictions/{m}.csv")
        _copy(src / f"{sd}timing.csv", dst / f"{sd}timing.csv")
        if not llm:
            continue
        if split == "val":
            predict_llm(tcfg, "val", llm, client, None, run, log=lambda _: None)
            self_consistency_study(tcfg, llm, client, run, log=lambda _: None)
            summarise(tcfg, "val", [*LOCAL_MODELS, *llm], llm, llm_per_class=0)
        else:
            per = int(cfg.get("eval.llm_sample_per_class"))
            ids = llm_sample_ids(tcfg, "test", per)
            predict_llm(tcfg, "test", llm, client, ids, run, log=lambda _: None)
            summarise(tcfg, "test", [*LOCAL_MODELS, *llm], llm)
    log("Rebuilding escalation analysis…")
    run_escalation(tcfg, log=lambda _: None)
    from triage_bench.report import ab_sample_size

    (dst / "ab_sample_size.json").write_text(
        json.dumps(ab_sample_size(tcfg), indent=2, sort_keys=True) + "\n"
    )
    misses = [*client.miss_labels]
    if (src / "replies_eval.json").exists():
        log("Rebuilding reply evaluation…")
        n = json.loads((src / "replies_eval.json").read_text())["n_requested"]
        client = _fresh(tcfg, make_client, misses)
        write_replies(tcfg, run_replies(tcfg, client, client.complete_many, n, log=lambda _: None))
    cfpb_present = (cfg.paths.data / "cfpb" / "sample.parquet").exists()
    if (src / "risk_eval.md").exists():
        log("Rebuilding risk evaluation…")
        client = _fresh(tcfg, make_client, misses)
        run = client.complete_many
        if cfpb_present:
            run_risk(tcfg, client, run, log=lambda _: None)
        else:
            rebuild_risk_without_cfpb(cfg, tcfg, client, run)
    misses += client.miss_labels
    log(
        f"{len(misses)} replayed LLM calls had no cached response and were treated as the "
        "failed calls they were in the live run (a miss that was not a failure would change "
        "the results)"
        + (": " + "; ".join(misses[:5]) + (" …" if len(misses) > 5 else "") if misses else ".")
    )
    return cfpb_present


def _fresh(tcfg: Config, make_client: Any, misses: list[str]) -> Any:
    """A new replay client per stage, so usage totals match those of the original command."""
    client = make_client(tcfg, "replay", run_id="verify")
    client.misses_as_failures = True
    return client


def rebuild_risk_without_cfpb(cfg: Config, tcfg: Config, client: Any, run: Any) -> None:
    """Replay the complaint LLM on the committed sample and the vulnerability detector."""
    from triage_bench.risk.complaints import llm_scores, run_llm
    from triage_bench.risk.run import run_detector

    out = tcfg.results_dir / "risk"
    out.mkdir(parents=True, exist_ok=True)
    if (cfg.results_dir / "risk" / "vulnerability_detections.csv").exists():
        run_detector(tcfg, client, run).to_csv(out / "vulnerability_detections.csv", index=False)
    sample_path = cfg.paths.data / "cfpb_llm_sample.csv"
    if not sample_path.exists() or not (cfg.results_dir / "risk" / "complaints.csv").exists():
        return
    sample = pd.read_csv(sample_path, dtype=str, keep_default_na=False)
    mapping = pd.read_csv(cfg.results_dir / "risk" / "issue_mapping.csv", keep_default_na=False)
    issues = sorted(set(mapping["issue_label"]))
    preds = run_llm(sample, issues, client, run)
    preds.to_csv(out / "complaints_llm_predictions.csv", index=False)
    # Check the committed LLM rows of complaints.csv against the replayed ones.
    committed = pd.read_csv(cfg.results_dir / "risk" / "complaints.csv")
    llm_rows = committed[committed["model"] == "llm_zeroshot"].reset_index(drop=True)
    llm_rows.to_csv(cfg.results_dir / "risk" / ".llm_rows_committed.csv", index=False)
    pd.DataFrame(llm_scores(preds, tcfg)).to_csv(out / ".llm_rows_committed.csv", index=False)


def run_verify(cfg: Config, log: Callable[[str], None] = print) -> bool:
    with tempfile.TemporaryDirectory(prefix="triage-verify-") as tmp:
        tcfg = Config(cfg.paths.root, results_dir=Path(tmp) / "results")
        try:
            cfpb_present = rebuild(cfg, tcfg, log)
            lines = diff_results(cfg.results_dir, tcfg.results_dir, cfpb_present)
        finally:
            (cfg.results_dir / "risk" / ".llm_rows_committed.csv").unlink(missing_ok=True)
    log("")
    for line in lines:
        log(str(line))
    fails = [x for x in lines if x.status == "FAIL"]
    passes = sum(x.status == "PASS" for x in lines)
    skips = sum(x.status == "SKIP" for x in lines)
    log("")
    log(f"{passes} passed, {len(fails)} failed, {skips} skipped.")
    log("PASS" if not fails else "FAIL")
    return not fails
