"""Draw the reproducible CFPB narrative sample. Same as `triage-bench data fetch --cfpb`.

Usage:  uv run python scripts/fetch_cfpb.py [--n 20000]

The CFPB stopped publishing complaint narratives in its live database in August 2026; earlier
narratives are in its FOIA reading-room archive, whose host refuses scripted downloads.
Download one or more "CCDB Export" ZIP files in a browser from
https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/
into data/cfpb/raw/, then run this. It samples about n/3 narratives from each of three
product families (seed 42) and writes data/cfpb/sample.parquet and data/cfpb/manifest.json
with the file hashes.
"""

from __future__ import annotations

import argparse
import sys

from triage_bench.config import Config
from triage_bench.risk.cfpb import fetch_cfpb


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20_000)
    args = ap.parse_args()
    cfg = Config()
    try:
        fetch_cfpb(cfg.paths.data / "cfpb" / "raw", cfg.paths.data / "cfpb", args.n, cfg.seed)
    except FileNotFoundError as e:
        print(e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
