"""Raw file access. Owner: Module 1.

The raw archive is large. Nothing here may load the whole file into memory
unconditionally: filter columns at read time and rows chunk by chunk.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.config import DATA_RAW, RAW_FILENAME


def _raw_path() -> Path:
    path = DATA_RAW / RAW_FILENAME
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Run `python scripts/download_data.py` first."
        )
    return path


def raw_columns() -> list[str]:
    """Column names of the raw file, without loading any data."""
    header = pd.read_csv(_raw_path(), nrows=0, low_memory=False)
    return list(header.columns)


def load_raw(usecols: list[str] | None = None, nrows: int | None = None) -> pd.DataFrame:
    """Load the raw file, optionally restricted to some columns or rows.

    For exploration only. Modelling code goes through `cohort.load_cohort()`.
    """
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