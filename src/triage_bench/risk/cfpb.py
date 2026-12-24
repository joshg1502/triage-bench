"""CFPB complaint narratives: load the FOIA archive exports and draw a reproducible sample.

The CFPB stopped publishing narratives in the live Consumer Complaint Database on
14 August 2026: the bulk CSV and the search API no longer carry them. Earlier narratives
are in the CFPB's FOIA reading-room archive as fixed ZIP exports (docs/DECISIONS.md, D16).
The archive host refuses scripted downloads, so the owner downloads one or more exports in a
browser into ``data/cfpb/raw/`` and ``triage-bench data fetch --cfpb`` samples from them.

Column names differ between CFPB formats, so the loader accepts the bulk-CSV names
("Consumer complaint narrative") and the API names (``complaint_what_happened``).
"""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd

from triage_bench.data import sha256_file

ARCHIVE_PAGE = (
    "https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/"
    "cfpb-consumer-complaint-database-narratives-archive/"
)

# Product family -> product names accepted (current CFPB taxonomy only, so the labels mean
# the same thing across the sample).
FAMILIES: dict[str, tuple[str, ...]] = {
    "Checking or savings account": ("Checking or savings account",),
    "Credit card": ("Credit card",),
    "Money transfer": ("Money transfer, virtual currency, or money service",),
}

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "complaint_id": ("Complaint ID", "complaint_id", "ComplaintID", "id"),
    "date_received": ("Date received", "date_received"),
    "product": ("Product", "product"),
    "issue": ("Issue", "issue"),
    "narrative": (
        "Consumer complaint narrative",
        "complaint_what_happened",
        "consumer_complaint_narrative",
        "Narrative",
        "narrative",
    ),
}
COLUMNS = list(COLUMN_ALIASES)


def _rename(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    for std, names in COLUMN_ALIASES.items():
        hit = next((c for c in df.columns if c in names), None)
        if hit is None:
            lower = {c.lower().strip(): c for c in df.columns}
            hit = next((lower[n.lower()] for n in names if n.lower() in lower), None)
        if hit is not None:
            mapping[hit] = std
    out = df.rename(columns=mapping)
    missing = [c for c in COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(f"CFPB file is missing columns {missing}; found {list(df.columns)[:20]}")
    return out[COLUMNS]


def _frames_from_member(z: zipfile.ZipFile, name: str) -> Iterator[pd.DataFrame]:
    lower = name.lower()
    with z.open(name) as f:
        if lower.endswith(".csv"):
            for chunk in pd.read_csv(f, dtype=str, chunksize=200_000):
                yield _rename(chunk)
        elif lower.endswith((".jsonl", ".ndjson")):
            reader: Any = pd.read_json(f, lines=True, chunksize=200_000)
            for chunk in reader:
                yield _rename(chunk.astype(str))
        elif lower.endswith(".json"):
            data: Any = json.load(io.TextIOWrapper(f, encoding="utf-8"))
            if isinstance(data, dict):
                data = data.get("hits", {}).get("hits", data.get("data", data))
            rows = [r.get("_source", r) if isinstance(r, dict) else r for r in data]
            yield _rename(pd.DataFrame(rows).astype(str))


def iter_archive(path: Path) -> Iterator[pd.DataFrame]:
    """Yield standardised frames from a CFPB export (a .zip, or a bare .csv/.json file)."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            members = [
                n
                for n in z.namelist()
                if n.lower().endswith((".csv", ".json", ".jsonl", ".ndjson"))
            ]
            if not members:
                raise ValueError(f"{path.name}: no CSV or JSON file inside")
            for m in members:
                yield from _frames_from_member(z, m)
    elif path.suffix.lower() == ".csv":
        for chunk in pd.read_csv(path, dtype=str, chunksize=200_000):
            yield _rename(chunk)
    else:
        raise ValueError(f"unsupported CFPB file {path.name}")


def family_of(product: str) -> str | None:
    return next((fam for fam, names in FAMILIES.items() if product in names), None)


def load_candidates(raw_files: list[Path], min_chars: int = 50) -> pd.DataFrame:
    """All rows from the three product families that have a narrative, de-duplicated."""
    keep = []
    for path in raw_files:
        for df in iter_archive(path):
            df = df.dropna(subset=["narrative", "product", "issue"])
            df = df[df["narrative"].str.strip().str.len() >= min_chars]
            fam = df["product"].map(family_of)
            df = df.assign(family=fam).dropna(subset=["family"])
            keep.append(df)
    if not keep:
        raise ValueError("no usable rows in the CFPB files")
    out = pd.concat(keep, ignore_index=True)
    out["complaint_id"] = out["complaint_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    return out.drop_duplicates("complaint_id").reset_index(drop=True)


def stratified_family_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """About n/3 rows per product family (all rows if a family has fewer), deterministic:
    rows are sorted by complaint ID before sampling."""
    per = n // len(FAMILIES)
    parts = []
    for fam in FAMILIES:
        g = df[df["family"] == fam].sort_values("complaint_id", key=lambda s: s.astype(int))
        parts.append(g.sample(n=min(per, len(g)), random_state=seed) if len(g) else g)
    out = pd.concat(parts).sort_values("complaint_id", key=lambda s: s.astype(int))
    return out.reset_index(drop=True)


def fetch_cfpb(
    raw_dir: Path, dest: Path, n: int = 20_000, seed: int = 42, log: Any = print
) -> dict[str, Any]:
    raw_files = sorted(
        p for p in raw_dir.glob("*") if p.suffix.lower() in (".zip", ".csv") and p.is_file()
    )
    if not raw_files:
        raise FileNotFoundError(
            f"No CFPB archive files in {raw_dir}. The CFPB no longer publishes narratives in "
            "its live database, and its archive host refuses scripted downloads. Download one "
            f"or more 'CCDB Export' ZIP files in a browser from\n  {ARCHIVE_PAGE}\ninto "
            f"{raw_dir}/ and run `triage-bench data fetch --cfpb` again."
        )
    log(f"Reading {len(raw_files)} CFPB file(s): {', '.join(p.name for p in raw_files)}")
    cands = load_candidates(raw_files)
    sample = stratified_family_sample(cands, n, seed)
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "sample.parquet"
    sample.to_parquet(out, index=False)
    manifest = {
        "source": "CFPB Consumer Complaint Database narratives archive (FOIA reading room)",
        "source_page": ARCHIVE_PAGE,
        "raw_files": {p.name: sha256_file(p) for p in raw_files},
        "families": {k: list(v) for k, v in FAMILIES.items()},
        "n_requested": n,
        "seed": seed,
        "candidates_by_family": cands["family"].value_counts().sort_index().to_dict(),
        "sample_by_family": sample["family"].value_counts().sort_index().to_dict(),
        "date_range": [str(sample["date_received"].min()), str(sample["date_received"].max())],
        "sample_sha256": sha256_file(out),
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"Wrote {len(sample):,} rows to {out}")
    return manifest


def load_sample(dest: Path) -> pd.DataFrame:
    path = dest / "sample.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No CFPB sample at {path}. Run `triage-bench data fetch --cfpb`.")
    return pd.read_parquet(path)
