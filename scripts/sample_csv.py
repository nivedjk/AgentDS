"""Cut a large CSV down to a uniform random sample of N rows.

Reads in chunks, so the full file never has to fit in memory. Accepts a
plain .csv or a .zip containing a single .csv.

Usage:
    python scripts/sample_csv.py INPUT OUTPUT [--rows 50000] [--seed 42]

Example:
    python scripts/sample_csv.py "~/Downloads/archive (6).zip" ais_sample_50k.csv
"""

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CHUNK_ROWS = 500_000


def open_csv(path: Path):
    if path.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(path)
        csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if len(csvs) != 1:
            raise SystemExit(f"expected exactly one .csv inside {path}, found {csvs}")
        return zf.open(csvs[0])
    return open(path, "rb")


def sample(path: Path, n_rows: int, seed: int) -> tuple[pd.DataFrame, int]:
    """Uniform sample without replacement: give every row a random key and
    keep the n_rows smallest keys seen so far."""
    rng = np.random.default_rng(seed)
    kept: pd.DataFrame | None = None
    total = 0
    with open_csv(path) as fh:
        for chunk in pd.read_csv(fh, chunksize=CHUNK_ROWS, low_memory=False):
            total += len(chunk)
            chunk["_key"] = rng.random(len(chunk))
            kept = chunk if kept is None else pd.concat([kept, chunk])
            kept = kept.nsmallest(n_rows, "_key")
            print(f"  read {total:,} rows", end="\r", flush=True)
    print()
    if kept is None:
        raise SystemExit(f"{path} has no data rows")
    kept = kept.drop(columns="_key").sort_index()
    return kept, total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df, total = sample(args.input.expanduser(), args.rows, args.seed)
    df.to_csv(args.output, index=False)
    size_mb = args.output.stat().st_size / 1e6
    print(f"wrote {len(df):,} of {total:,} rows to {args.output} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
