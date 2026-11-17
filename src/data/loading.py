"""Raw file access. Owner: Module 1.

The raw archive is large. Nothing here may load the whole file into memory
unconditionally: filter columns at read time and rows chunk by chunk.
"""

from __future__ import annotations

import pandas as pd


def raw_columns() -> list[str]:
    """Column names of the raw file, without loading any data.

    Use this to verify that every name in `config.LEAKY_COLUMNS` actually
    exists in the snapshot you downloaded. Names differ between snapshots, and
    a blacklist entry that matches nothing silently protects nothing.
    """
    raise NotImplementedError("TODO(M1)")


def load_raw(usecols: list[str] | None = None, nrows: int | None = None) -> pd.DataFrame:
    """Load the raw file, optionally restricted to some columns or rows.

    For exploration only. Modelling code goes through `cohort.load_cohort()`.
    """
    raise NotImplementedError("TODO(M1)")


def profile_raw() -> pd.DataFrame:
    """One row per column: dtype, % missing, n unique, sample values.

    This is the seed of docs/01_DATA_DICTIONARY.md. The three judgement
    columns - description, when it is recorded, available at decision - are
    filled in by hand.
    """
    raise NotImplementedError("TODO(M1)")
