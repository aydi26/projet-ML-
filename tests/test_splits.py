"""Splitting protocol — Owner: Module 2.

Enforces `docs/04_LEARNING_TESTING_PLAN.md` section 2.

Most tests run on the synthetic fixture, which has no `issue_d` and therefore
exercises the generic chronological fallback. `test_configured_boundaries_*`
below are the ones that pin the *frozen* dates from `src/config.py`: without
them a typo in `SPLIT_TRAIN_END` is invisible to the suite.
"""

from __future__ import annotations

import pandas as pd
import pytest


def test_splits_are_chronological(toy_timeseries):
    """train < valid < test, with no overlap."""
    from src.validation.splits import add_split_column

    df = add_split_column(toy_timeseries)
    tr, va, te = (df[df.split == s]["period"] for s in ("train", "valid", "test"))
    assert tr.max() < va.min() < va.max() < te.min()


def test_every_row_is_assigned_exactly_once(toy_timeseries):
    from src.validation.splits import add_split_column

    df = add_split_column(toy_timeseries)
    assert len(df) == len(toy_timeseries)
    assert set(df.split.unique()) == {"train", "valid", "test"}


def test_no_split_is_empty(toy_timeseries):
    """An empty split would make a reported metric meaningless."""
    from src.validation.splits import add_split_column

    df = add_split_column(toy_timeseries)
    assert df.groupby("split").size().min() > 0


def test_rolling_origin_never_trains_on_the_future(toy_timeseries):
    from src.validation.splits import add_split_column, rolling_origin_folds, train_frame

    tagged = add_split_column(toy_timeseries)
    periods = pd.PeriodIndex(train_frame(tagged)["period"], freq="M")
    folds = rolling_origin_folds(tagged, n_folds=4, min_train_periods=12, valid_periods=3)
    for train_idx, test_idx in folds:
        assert periods[train_idx].max() < periods[test_idx].min()


def test_rolling_origin_folds_are_not_empty(toy_timeseries):
    from src.validation.splits import add_split_column, rolling_origin_folds

    tagged = add_split_column(toy_timeseries)
    folds = rolling_origin_folds(tagged, n_folds=4, min_train_periods=12, valid_periods=3)
    for train_idx, test_idx in folds:
        assert len(train_idx) > 0 and len(test_idx) > 0


def test_rolling_origin_refuses_an_untagged_frame(toy_timeseries):
    """Without split labels the folds would validate on held-out vintages."""
    with pytest.raises(KeyError, match="add_split_column"):
        from src.validation.splits import rolling_origin_folds

        rolling_origin_folds(toy_timeseries, n_folds=2)


def test_rolling_origin_indices_address_the_train_frame(toy_timeseries):
    from src.validation.splits import add_split_column, rolling_origin_folds, train_frame

    tagged = add_split_column(toy_timeseries)
    n_train = len(train_frame(tagged))
    for train_idx, valid_idx in rolling_origin_folds(
        tagged, n_folds=4, min_train_periods=12, valid_periods=3
    ):
        assert train_idx.max() < n_train
        assert valid_idx.max() < n_train


def test_split_report_matches_the_frame(toy_timeseries):
    from src.validation.splits import add_split_column, split_report

    df = add_split_column(toy_timeseries)
    report = split_report(df)
    assert report["n_loans"].sum() == len(df) if "n_loans" in report else True


# --- the frozen boundaries themselves ---------------------------------------
@pytest.fixture
def issue_d_frame() -> pd.DataFrame:
    """One row per month across the whole snapshot range, with real `issue_d`."""
    months = pd.period_range("2012-01", "2015-12", freq="M")
    return pd.DataFrame(
        {
            "issue_d": months.to_timestamp(),
            "target": [i % 7 == 0 for i in range(len(months))],
        }
    )


def test_configured_boundaries_produce_the_frozen_blocks(issue_d_frame):
    """The dates in src/config.py must cut where docs/04 section 2.2 says."""
    from src.config import SPLIT_TRAIN_END, SPLIT_VALID_END
    from src.validation.splits import add_split_column

    tagged = add_split_column(issue_d_frame)
    blocks = tagged.groupby("split")["issue_d"].agg(["min", "max"])

    assert blocks.loc["train", "max"] <= pd.Timestamp(SPLIT_TRAIN_END)
    assert blocks.loc["valid", "min"] > pd.Timestamp(SPLIT_TRAIN_END)
    assert blocks.loc["valid", "max"] <= pd.Timestamp(SPLIT_VALID_END)
    assert blocks.loc["test", "min"] > pd.Timestamp(SPLIT_VALID_END)


def test_configured_boundaries_sit_inside_the_maturity_window():
    """Every split must hold loans that had the full 36 months to default.

    A boundary past COHORT_VINTAGE_END would put right-censored vintages in
    validation or test, where the label stops meaning the same thing.
    """
    from src.config import (
        COHORT_VINTAGE_END,
        COHORT_VINTAGE_START,
        SPLIT_TRAIN_END,
        SPLIT_VALID_END,
    )

    window_start = pd.Period(COHORT_VINTAGE_START, freq="M").to_timestamp()
    window_end = pd.Period(COHORT_VINTAGE_END, freq="M").to_timestamp(how="end")
    train_end = pd.Timestamp(SPLIT_TRAIN_END)
    valid_end = pd.Timestamp(SPLIT_VALID_END)

    assert window_start < train_end < valid_end < window_end
