"""Leakage guards. Owner: Module 2.

The brief caps the technical grade at 10/20 for uncaught leakage. Rather than
relying on anyone remembering the rules, they are encoded as assertions called
from every notebook and re-run by pytest.

One function per vector of docs/04_LEARNING_TESTING_PLAN.md section 5.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import LEAKY_COLUMNS


class LeakageError(AssertionError):
    """Raised when a guard fails. Never catch this - fix the pipeline."""


def assert_no_leaky_columns(df: pd.DataFrame, *, context: str = "") -> None:
    """Vector 1 - no post-outcome column may reach the model."""
    present = sorted(set(LEAKY_COLUMNS).intersection(df.columns))
    if present:
        where = f" in {context}" if context else ""
        raise LeakageError(
            f"Post-outcome columns are present{where}: {present}"
        )


def assert_temporal_order(train_dates, valid_dates, test_dates) -> None:
    """Vector 2 - train strictly precedes valid, which strictly precedes test.

    This is the guard a shuffled split fails. Must also fail loudly when a
    split is empty, rather than comparing against a NaN.
    """
    parsed = []
    for name, dates in (
        ("train", train_dates),
        ("validation", valid_dates),
        ("test", test_dates),
    ):
        try:
            values = pd.Series(dates)
            if values.empty:
                raise LeakageError(f"The {name} date set is empty.")
            if isinstance(values.dtype, pd.PeriodDtype):
                values = values.dt.to_timestamp()
            else:
                values = pd.to_datetime(values, errors="coerce")
        except (TypeError, ValueError) as exc:
            raise LeakageError(f"Could not parse {name} dates: {exc}") from exc
        if values.isna().any():
            raise LeakageError(f"The {name} date set contains missing or invalid dates.")
        parsed.append(values)

    train_dates_parsed, valid_dates_parsed, test_dates_parsed = parsed
    if not (
        train_dates_parsed.max() < valid_dates_parsed.min()
        and valid_dates_parsed.max() < test_dates_parsed.min()
    ):
        raise LeakageError(
            "Temporal order violated: require max(train) < min(validation) "
            "and max(validation) < min(test)."
        )


def assert_fitted_on_train_only(estimator, n_train: int) -> None:
    """Vector 3 - a fitted transformer must not have seen more than n_train rows.

    Many sklearn transformers expose `n_samples_seen_`, which makes the
    violation provable rather than a matter of trust.
    """
    if not isinstance(n_train, (int, np.integer)) or isinstance(n_train, bool) or n_train < 1:
        raise ValueError("n_train must be a positive integer.")
    if not hasattr(estimator, "n_samples_seen_"):
        raise LeakageError(
            f"{type(estimator).__name__} does not expose n_samples_seen_; "
            "cannot verify the number of rows used during fit."
        )

    seen = np.asarray(estimator.n_samples_seen_)
    if seen.size == 0 or not np.issubdtype(seen.dtype, np.number):
        raise LeakageError("Estimator has an invalid n_samples_seen_ value.")
    if not np.isfinite(seen).all():
        raise LeakageError("Estimator has a non-finite n_samples_seen_ value.")
    max_seen = float(seen.max())
    if max_seen > n_train:
        raise LeakageError(
            f"Estimator was fitted on {max_seen} rows, exceeding the "
            f"{n_train} training rows."
        )


def assert_no_group_overlap(train_groups, test_groups) -> None:
    """Vector 4 - the same entity must not appear on both sides of a split."""
    train = pd.Series(train_groups)
    test = pd.Series(test_groups)
    if train.empty or test.empty:
        raise LeakageError("Train and test group sets must both be non-empty.")
    if train.isna().any() or test.isna().any():
        raise LeakageError(
            "Missing group identifiers prevent proving that the splits are disjoint."
        )

    overlap = pd.Index(train.unique()).intersection(pd.Index(test.unique()))
    if not overlap.empty:
        sample = overlap[:10].tolist()
        raise LeakageError(
            f"Train and test share {len(overlap)} group identifier(s), "
            f"for example {sample}."
        )


#: Identifier-like columns that make every row trivially unique, so including
#: them in a duplicate check guarantees it can never fire.
_IDENTIFIER_COLUMNS = frozenset({"id", "member_id", "url", "split"})


def assert_no_duplicate_rows_across_splits(df: pd.DataFrame, subset=None) -> None:
    """Vector 8 - identical rows split across train and test inflate scores.

    By default the comparison excludes identifier columns. `id` is unique per
    loan with no missing values, so a default of "all columns" made the guard
    vacuous: two byte-identical applications in different splits passed.
    """
    if df.empty:
        return

    if subset is None:
        columns = [column for column in df.columns if column not in _IDENTIFIER_COLUMNS]
        if not columns:
            raise ValueError(
                "Every column is identifier-like; pass an explicit subset= to "
                "say which columns define a duplicate."
            )
    elif isinstance(subset, str):
        columns = [subset]
    else:
        columns = list(subset)
    columns = [column for column in columns if column != "split"]
    missing_columns = set(columns) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Duplicate-check columns not found: {sorted(missing_columns)}")
    if not columns:
        raise ValueError("At least one column is required for duplicate checking.")

    duplicate_mask = df.duplicated(subset=columns, keep=False)
    if not duplicate_mask.any():
        return
    if "split" not in df.columns:
        raise LeakageError(
            f"Found {int(duplicate_mask.sum())} duplicate row(s); split labels "
            "are required to determine whether duplicates cross splits."
        )

    duplicates = df.loc[duplicate_mask]
    grouped = (
        duplicates.groupby(columns[0] if len(columns) == 1 else columns, dropna=False)[
            "split"
        ]
        .nunique(dropna=False)
    )
    crossing_groups = int((grouped > 1).sum())
    if crossing_groups:
        raise LeakageError(
            f"Found {crossing_groups} duplicate row group(s) in more than one split."
        )


def leakage_report(df: pd.DataFrame) -> pd.DataFrame:
    """Audit table of blacklisted columns still present. Evidence for AI_AUDIT."""
    present = [column for column in LEAKY_COLUMNS if column in df.columns]
    return pd.DataFrame(
        [
            {"column": column, "n_non_null": int(df[column].notna().sum())}
            for column in present
        ],
        columns=["column", "n_non_null"],
    )
