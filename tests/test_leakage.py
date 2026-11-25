"""Leakage guards — Owner: Module 2.

One test per vector of `docs/04_LEARNING_TESTING_PLAN.md` section 5.

The brief caps the technical grade at 10/20 for uncaught leakage. These tests
are what turns "we were careful" into "we can prove it".

Remove `@pytest.mark.skip` as you implement each guard.
"""

from __future__ import annotations

import pandas as pd
import pytest

# --- Vector 1: target leakage ----------------------------------------------
def test_leaky_column_is_rejected(toy_leaky):
    """A post-outcome column in the feature matrix must raise."""
    from src.validation.leakage import LeakageError, assert_no_leaky_columns

    with pytest.raises(LeakageError):
        assert_no_leaky_columns(toy_leaky)


def test_clean_frame_passes(toy_timeseries):
    from src.validation.leakage import assert_no_leaky_columns

    assert_no_leaky_columns(toy_timeseries)  # must not raise


def test_blacklist_entries_exist_in_the_data(toy_leaky):
    """The synthetic post-outcome fixture must be represented in the blacklist."""
    from src.config import LEAKY_COLUMNS

    assert "recoveries" in LEAKY_COLUMNS
    assert "recoveries" in toy_leaky.columns


def test_blacklist_names_exist_in_the_raw_schema():
    """Every blacklist entry must name a real column.

    A misspelled entry silently protects nothing: the guard looks for a column
    that can never be present, and the real post-outcome column sails through.
    """
    import pytest

    from src.config import LEAKY_COLUMNS

    try:
        from src.data.loading import raw_columns

        header = set(raw_columns())
    except FileNotFoundError:
        pytest.skip("raw snapshot not downloaded")

    unknown = sorted(set(LEAKY_COLUMNS) - header)
    assert not unknown, f"blacklist names absent from the raw schema: {unknown}"


# --- Vector 2: temporal leakage --------------------------------------------
def test_shuffled_split_is_rejected(toy_timeseries):
    """The guard a random split must fail. This is the whole point."""
    from src.validation.leakage import LeakageError, assert_temporal_order

    shuffled = toy_timeseries.sample(frac=1.0, random_state=42).reset_index(drop=True)
    n = len(shuffled) // 3
    with pytest.raises(LeakageError):
        assert_temporal_order(
            shuffled["period"][:n],
            shuffled["period"][n : 2 * n],
            shuffled["period"][2 * n :],
        )


def test_empty_split_fails_loudly(toy_timeseries):
    """A misconfigured window must raise a readable error, not a TypeError."""
    from src.validation.leakage import LeakageError, assert_temporal_order

    with pytest.raises(LeakageError):
        assert_temporal_order(
            toy_timeseries["period"], toy_timeseries["period"], toy_timeseries["period"][:0]
        )


# --- Vector 3: preprocessing leakage ---------------------------------------
def test_transformer_fitted_on_full_frame_is_detected(toy_timeseries):
    """The classic mistake: fit on everything, split afterwards."""
    from sklearn.preprocessing import StandardScaler

    from src.validation.leakage import LeakageError, assert_fitted_on_train_only

    scaler = StandardScaler().fit(toy_timeseries[["amount", "income"]])
    with pytest.raises(LeakageError):
        assert_fitted_on_train_only(scaler, n_train=len(toy_timeseries) // 2)


# --- Vector 4: group leakage -----------------------------------------------
def test_entity_appearing_in_both_splits_is_rejected(toy_timeseries):
    from src.validation.leakage import LeakageError, assert_no_group_overlap

    ids = toy_timeseries["entity_id"]
    with pytest.raises(LeakageError):
        assert_no_group_overlap(ids, ids)


# --- Vector 8: duplicate leakage -------------------------------------------
def test_duplicate_rows_across_splits_are_rejected(toy_timeseries):
    from src.validation.leakage import (
        LeakageError,
        assert_no_duplicate_rows_across_splits,
    )

    duped = toy_timeseries.head(100)
    with pytest.raises(LeakageError):
        assert_no_duplicate_rows_across_splits(duped.loc[duped.index.repeat(2)])


def test_duplicate_rows_in_different_splits_are_rejected(toy_timeseries):
    from src.validation.leakage import (
        LeakageError,
        assert_no_duplicate_rows_across_splits,
    )

    row = toy_timeseries.iloc[[0]]
    duplicated = pd.concat(
        [row.assign(split="train"), row.assign(split="test")],
        ignore_index=True,
    )
    with pytest.raises(LeakageError):
        assert_no_duplicate_rows_across_splits(duplicated)


def test_leakage_report_lists_blacklisted_columns(toy_leaky):
    from src.validation.leakage import leakage_report

    report = leakage_report(toy_leaky)
    assert report["column"].tolist() == ["recoveries"]
    assert report["n_non_null"].tolist() == [len(toy_leaky)]
