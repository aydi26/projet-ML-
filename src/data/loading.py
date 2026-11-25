"""Raw file access. Owner: Module 1.

The raw archive is large. Nothing here may load the whole file into memory
unconditionally: filter columns at read time and rows chunk by chunk.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from src.config import (
    DATA_RAW,
    RAW_FILENAME,
    RAW_FILENAME_VARIANTS,
    RAW_SHA256_CSV,
)


def _raw_path() -> Path:
    """Locate the raw snapshot, whichever way it was downloaded.

    Kaggle serves `accepted_2007_to_2018Q4.csv.gz`; the Hugging Face mirror
    serves the same CSV uncompressed. pandas reads either transparently, so
    accepting both keeps a teammate from being blocked by their download route.
    """
    for name in RAW_FILENAME_VARIANTS:
        candidate = DATA_RAW / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Raw dataset not found in {DATA_RAW}. Looked for: "
        f"{', '.join(RAW_FILENAME_VARIANTS)}. "
        "Run `python scripts/download_data.py` first."
    )


def verify_raw_checksum(*, strict: bool = False) -> str | None:
    """SHA-256 of the resolved raw file, compared with the recorded snapshot.

    Only the uncompressed CSV has a recorded digest (gzip output is not
    byte-reproducible), so this returns None for any other variant rather than
    failing a teammate who downloaded the Kaggle archive. Reads ~1.6 GB.
    """
    path = _raw_path()
    if path.name != RAW_FILENAME:
        return None

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    actual = digest.hexdigest()

    if actual != RAW_SHA256_CSV:
        message = (
            f"{path.name} has SHA-256 {actual}, expected {RAW_SHA256_CSV}. "
            "This is a different snapshot; every number in docs/ was measured "
            "on the recorded one."
        )
        if strict:
            raise ValueError(message)
        print(f"WARNING: {message}")
    return actual


def raw_columns() -> list[str]:
    """Column names of the raw file, without loading any data."""
    header = pd.read_csv(_raw_path(), nrows=0, low_memory=False)
    return list(header.columns)


def load_raw(
    usecols: list[str] | None = None,
    nrows: int | None = None,
    *,
    allow_full_file: bool = False,
) -> pd.DataFrame:
    """Load the raw file, optionally restricted to some columns or rows.

    For exploration only. Modelling code goes through `cohort.load_cohort()`.

    The module contract is that nothing here loads the whole file
    unconditionally: 2.26 M rows x 151 columns is roughly 6.5 GB in memory.
    Asking for everything therefore requires `allow_full_file=True`.
    """
    if usecols is None and nrows is None and not allow_full_file:
        raise ValueError(
            "load_raw() would read all 151 columns of all 2,260,701 rows "
            "(~6.5 GB). Pass usecols=, nrows=, or allow_full_file=True."
        )
    return pd.read_csv(_raw_path(), usecols=usecols, nrows=nrows, low_memory=False)


def profile_raw(sample_rows: int = 100_000) -> pd.DataFrame:
    """One row per column: dtype, % missing, n unique, sample values.

    This is the seed of docs/01_DATA_DICTIONARY.md. The three judgement
    columns - description, when it is recorded, available at decision - are
    filled in by hand.
    """
    df = load_raw(nrows=sample_rows)
    records = []
    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        samples = non_null.unique()[:3].tolist() if len(non_null) > 0 else []
        records.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "pct_missing": round(float(s.isna().mean() * 100), 2),
                "n_unique": int(s.nunique(dropna=True)),
                "sample_values": ", ".join(map(str, samples)),
            }
        )
    return pd.DataFrame(records)