"""Splitting protocol. Owner: Module 2.

Implements docs/04_LEARNING_TESTING_PLAN.md section 2. The protocol is frozen
there before any model is fitted; this file only enforces it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (
    SPLIT_TRAIN_END,
    SPLIT_VALID_END,
    TARGET,
    TIME_COLUMN,
)


def _time_values(df: pd.DataFrame) -> pd.Series:
    """Return parsed timestamps, accepting the synthetic fixture's `period`."""
    time_column = TIME_COLUMN if TIME_COLUMN in df.columns else "period"
    if time_column not in df.columns:
        raise KeyError(
            f"Expected time column {TIME_COLUMN!r} or fallback 'period'."
        )

    values = df[time_column]
    if isinstance(values.dtype, pd.PeriodDtype):
        parsed = values.dt.to_timestamp()
    else:
        parsed = pd.to_datetime(values, errors="coerce")

    if parsed.isna().any():
        count = int(parsed.isna().sum())
        raise ValueError(f"{time_column!r} contains {count} missing or invalid dates.")
    return parsed


def _nonempty_split_dates(
    times: pd.Series, labels: pd.Series
) -> tuple[pd.Series, pd.Series, pd.Series]:
    dates = tuple(times[labels == split] for split in ("train", "valid", "test"))
    if any(values.empty for values in dates):
        counts = labels.value_counts().reindex(
            ["train", "valid", "test"], fill_value=0
        )
        raise ValueError(
            "Configured temporal boundaries produced an empty split: "
            f"{counts.to_dict()}"
        )
    return dates


def add_split_column(df: pd.DataFrame) -> pd.DataFrame:
    """Tag every row as train / valid / test.

    Uses the frozen configured boundaries for the real `issue_d` data. A
    generic chronological 70/15/15 split is provided for synthetic fixtures.
    """
    if df.empty:
        raise ValueError("Cannot split an empty dataframe.")

    times = _time_values(df)
    if TIME_COLUMN in df.columns:
        train_end = pd.Timestamp(SPLIT_TRAIN_END)
        valid_end = pd.Timestamp(SPLIT_VALID_END)
        if train_end >= valid_end:
            raise ValueError("SPLIT_TRAIN_END must be earlier than SPLIT_VALID_END.")
        labels = pd.Series(
            np.select(
                [times <= train_end, times <= valid_end],
                ["train", "valid"],
                default="test",
            ),
            index=df.index,
            name="split",
        )
    else:
        unique_times = pd.Index(times.unique()).sort_values()
        if len(unique_times) < 3:
            raise ValueError("A chronological split needs at least three periods.")
        train_end_idx = max(1, int(len(unique_times) * 0.70))
        valid_end_idx = max(train_end_idx + 1, int(len(unique_times) * 0.85))
        valid_end_idx = min(valid_end_idx, len(unique_times) - 1)
        train_end = unique_times[train_end_idx - 1]
        valid_end = unique_times[valid_end_idx - 1]
        labels = pd.Series(
            np.select(
                [times <= train_end, times <= valid_end],
                ["train", "valid"],
                default="test",
            ),
            index=df.index,
            name="split",
        )

    train_dates, valid_dates, test_dates = _nonempty_split_dates(times, labels)
    if not (
        train_dates.max() < valid_dates.min()
        and valid_dates.max() < test_dates.min()
    ):
        raise ValueError("Temporal split boundaries overlap or are out of order.")

    result = df.copy()
    result["split"] = labels
    return result


def split_frames(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, valid, test)."""
    tagged = add_split_column(df)
    return tuple(
        tagged.loc[tagged["split"] == split].copy()
        for split in ("train", "valid", "test")
    )


def train_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The training block, and the exact frame `rolling_origin_folds` indexes.

    Use it so that fold indices and feature matrix cannot drift apart:

        tagged = add_split_column(cohort)
        X = train_frame(tagged)
        folds = rolling_origin_folds(tagged)   # positions into X
    """
    if "split" not in df.columns:
        raise KeyError("Expected a 'split' column; call add_split_column first.")
    return df.loc[df["split"] == "train"]


def rolling_origin_folds(
    df: pd.DataFrame,
    n_folds: int = 4,
    min_train_periods: int = 12,
    valid_periods: int = 6,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Forward-chaining CV folds over the training block only.

    The time-series analogue of KFold. Each fold validates on a fixed window of
    `valid_periods` periods immediately after its training window, so the
    cross-validation horizon matches the deployment horizon of the frozen
    protocol (train -> the next six months) instead of drifting with the number
    of folds.

    Returned indices are positions into `train_frame(df)`, NOT into `df`. The
    earlier version returned positions into whatever frame it was handed and
    only restricted itself to the training rows *if* a `split` column happened
    to be present, so calling it on an untagged cohort silently validated on
    the held-out test vintages.

    Caveat before using it with an ensemble: these folds are NOT a partition -
    the first `min_train_periods` periods never appear in a validation fold.
    Some sklearn meta-estimators require a partition and will refuse.
    """
    for name, value in (
        ("n_folds", n_folds),
        ("min_train_periods", min_train_periods),
        ("valid_periods", valid_periods),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if df.empty:
        raise ValueError("Cannot create folds from an empty dataframe.")
    if "split" not in df.columns:
        raise KeyError(
            "rolling_origin_folds requires a 'split' column so that folds cannot "
            "reach into validation or test. Call add_split_column(df) first."
        )

    train = train_frame(df)
    if train.empty:
        raise ValueError("No training rows are available for rolling-origin CV.")
    times = _time_values(train).reset_index(drop=True)
    positions = np.arange(len(train))

    unique_times = pd.Index(times.unique()).sort_values()
    needed = min_train_periods + n_folds * valid_periods
    if len(unique_times) < needed:
        raise ValueError(
            f"Need at least {needed} distinct training periods for {n_folds} folds "
            f"of {valid_periods} period(s) after {min_train_periods} initial "
            f"training periods; got {len(unique_times)}."
        )

    folds = []
    for fold in range(n_folds):
        split_at = min_train_periods + fold * valid_periods
        validation_times = unique_times[split_at : split_at + valid_periods]
        train_mask = (times < validation_times[0]).to_numpy()
        valid_mask = times.isin(validation_times).to_numpy()
        train_idx = positions[train_mask]
        valid_idx = positions[valid_mask]
        if train_idx.size == 0 or valid_idx.size == 0:
            raise ValueError("Rolling-origin CV produced an empty fold.")
        if times[train_mask].max() >= times[valid_mask].min():
            raise ValueError("A rolling-origin fold trains on the future.")
        folds.append((train_idx, valid_idx))
    return folds


def split_report(df: pd.DataFrame) -> pd.DataFrame:
    """Rows, period range and target rate per split.

    A target rate that visibly drifts across splits is a feature of the report,
    not a problem: it is the evidence that the protocol was necessary.
    """
    if "split" not in df.columns:
        raise KeyError("Expected a 'split' column; call add_split_column first.")

    times = _time_values(df)
    rows = []
    for split in ("train", "valid", "test"):
        mask = df["split"].eq(split)
        if not mask.any():
            continue
        split_times = times[mask]
        record = {
            "split": split,
            "n_loans": int(mask.sum()),
            "period_start": split_times.min().strftime("%Y-%m-%d"),
            "period_end": split_times.max().strftime("%Y-%m-%d"),
        }
        record["target_rate"] = (
            float(df.loc[mask, TARGET].mean()) if TARGET in df.columns else np.nan
        )
        rows.append(record)
    return pd.DataFrame(rows)


def main() -> int:
    """Build the cohort and print the configured split and CV summary."""
    from src.data.cohort import load_cohort

    cohort = load_cohort()
    tagged = add_split_column(cohort)
    del cohort

    print(split_report(tagged).to_string(index=False))
    counts = tagged["split"].value_counts().reindex(
        ["train", "valid", "test"], fill_value=0
    )
    print("\nSplit sizes:")
    print(counts.to_string())

    folds = rolling_origin_folds(tagged)
    print(f"\nRolling-origin folds: {len(folds)}")
    for number, (train_idx, valid_idx) in enumerate(folds, start=1):
        print(f"  Fold {number}: train={len(train_idx)}, valid={len(valid_idx)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
