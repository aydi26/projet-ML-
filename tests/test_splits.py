"""Splitting protocol — Owner: Module 2.

Enforces `docs/04_LEARNING_TESTING_PLAN.md` section 2.
Remove `@pytest.mark.skip` as you implement `src/validation/splits.py`.
"""

from __future__ import annotations

import pandas as pd
import pytest

pytestmark = pytest.mark.skip(reason="TODO(M2): implement src/validation/splits.py")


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
    from src.validation.splits import rolling_origin_folds

    periods = pd.PeriodIndex(toy_timeseries["period"], freq="M")
    for train_idx, test_idx in rolling_origin_folds(toy_timeseries, n_folds=4):
        assert periods[train_idx].max() < periods[test_idx].min()


def test_rolling_origin_folds_are_not_empty(toy_timeseries):
    from src.validation.splits import rolling_origin_folds

    for train_idx, test_idx in rolling_origin_folds(toy_timeseries, n_folds=4):
        assert len(train_idx) > 0 and len(test_idx) > 0


def test_split_report_matches_the_frame(toy_timeseries):
    from src.validation.splits import add_split_column, split_report

    df = add_split_column(toy_timeseries)
    report = split_report(df)
    assert report["n_loans"].sum() == len(df) if "n_loans" in report else True
