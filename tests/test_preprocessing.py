"""Feature engineering and preprocessing — Owner: Module 1.

Enforces the row-wise / fitted contract of
`docs/03_PREPROCESSING_RATIONALE.md` section 2.

Remove `@pytest.mark.skip` as you implement `src/features/`.
"""

from __future__ import annotations

import pandas as pd
import pytest

pytestmark = pytest.mark.skip(reason="TODO(M1): implement src/features/")


def test_engineering_is_row_wise(toy_timeseries):
    """THE contract test for src/features/engineering.py.

    If transforming the frame in two halves differs from transforming it whole,
    some transform depends on other rows — it is a *fitted* transform and
    belongs inside the Pipeline, not here. Applied before the split, it leaks.
    """
    from src.features.engineering import engineer_features

    whole = engineer_features(toy_timeseries)
    half = len(toy_timeseries) // 2
    piecewise = pd.concat(
        [
            engineer_features(toy_timeseries.iloc[:half]),
            engineer_features(toy_timeseries.iloc[half:]),
        ],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(
        whole.reset_index(drop=True), piecewise, check_dtype=False
    )


def test_percentage_strings_are_parsed(toy_timeseries):
    """Since pandas 3.0 text columns use the `str` dtype, not `object`.

    Code that branches on `dtype == object` silently turns every value into
    NaN, which only surfaces much later as an imputer warning.
    """
    from src.features.engineering import engineer_features

    out = engineer_features(toy_timeseries)
    assert pd.api.types.is_numeric_dtype(out["ratio_pct"])
    assert out["ratio_pct"].notna().any()


def test_preprocessor_is_returned_unfitted():
    """build_preprocessor must NOT be fitted — the Pipeline fits it per fold."""
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted

    from src.features.preprocessing import build_preprocessor

    prep = build_preprocessor(["amount", "income"], ["category"])
    with pytest.raises(NotFittedError):
        check_is_fitted(prep)


def test_unseen_categories_do_not_crash(toy_timeseries):
    """A category appearing only in the later period must be handled, not learned."""
    from src.features.preprocessing import build_preprocessor

    train = toy_timeseries[toy_timeseries.category != "d"]
    later = toy_timeseries[toy_timeseries.category == "d"]
    prep = build_preprocessor(["amount"], ["category"]).fit(train[["amount", "category"]])
    prep.transform(later[["amount", "category"]])  # must not raise


def test_leaky_column_cannot_reach_the_feature_matrix(toy_leaky):
    """select_feature_columns must refuse a blacklisted column."""
    from src.features.engineering import select_feature_columns
    from src.validation.leakage import LeakageError

    with pytest.raises(LeakageError):
        select_feature_columns(toy_leaky)
