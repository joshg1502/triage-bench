"""Fetch and load Banking77 (PolyAI, CC BY 4.0).

The official Parquet files are downloaded from Hugging Face into ``data/banking77/``
with their SHA-256 hashes, so a run manifest can prove which bytes it used.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import httpx
import pandas as pd

from triage_bench.labels import N_CLASSES

SPLITS = ("train", "test")
EXPECTED_ROWS = {"train": 10003, "test": 3080}


class DataNotFoundError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_banking77(dest: Path, base_url: str, from_dir: Path | None = None) -> dict[str, str]:
    """Download (or copy from ``from_dir``) the train and test Parquet files.

    Returns a mapping of file name to SHA-256 and writes ``manifest.json`` alongside.
    """
    dest.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for split in SPLITS:
        target = dest / f"{split}.parquet"
        if from_dir is not None:
            shutil.copyfile(from_dir / f"{split}.parquet", target)
        else:
            url = f"{base_url.rstrip('/')}/{split}-00000-of-00001.parquet"
            with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as r:
                r.raise_for_status()
                with target.open("wb") as f:
                    for chunk in r.iter_bytes():
                        f.write(chunk)
        validate_frame(pd.read_parquet(target), split)
        hashes[target.name] = sha256_file(target)
    source = str(from_dir) if from_dir is not None else base_url
    (dest / "manifest.json").write_text(
        json.dumps({"source": source, "sha256": hashes}, indent=2) + "\n"
    )
    return hashes


def validate_frame(df: pd.DataFrame, split: str) -> None:
    if list(df.columns) != ["text", "label"]:
        raise ValueError(f"{split}: unexpected columns {list(df.columns)}")
    if df["label"].min() < 0 or df["label"].max() >= N_CLASSES:
        raise ValueError(f"{split}: labels outside 0..{N_CLASSES - 1}")
    if df["text"].isna().any():
        raise ValueError(f"{split}: missing text")


def load_banking77(src: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the raw official train and test frames (columns ``text``, ``label``)."""
    frames = []
    for split in SPLITS:
        path = src / f"{split}.parquet"
        if not path.exists():
            raise DataNotFoundError(f"{path} not found. Run `triage-bench data fetch` first.")
        df = pd.read_parquet(path)
        validate_frame(df, split)
        frames.append(df.reset_index(drop=True))
    return frames[0], frames[1]


def data_hashes(src: Path) -> dict[str, str]:
    manifest = src / "manifest.json"
    if manifest.exists():
        hashes: dict[str, str] = json.loads(manifest.read_text())["sha256"]
        return hashes
    return {p.name: sha256_file(p) for p in sorted(src.glob("*.parquet"))}
