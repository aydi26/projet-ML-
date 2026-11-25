"""Feature engineering and preprocessing — Owner: Module 1.

Enforces the row-wise / fitted contract of
`docs/03_PREPROCESSING_RATIONALE.md` section 2.
"""

from __future__ import annotations

import pandas as pd
import pytest


def test_engineering_is_row_wise(toy_timeseries):
    """THE contract test for src/features/engineering.py."""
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
    """Since pandas 3.0 text columns use the `str` dtype, not `object`."""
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


def test_lending_club_features_require_timing_review():
    """Unverified Lending Club fields stay out; scorecard fields are opt-in."""
    from src.features.engineering import engineer_features, select_feature_columns

    frame = pd.DataFrame(
        {
            "application_type": ["Individual", "Individual"],
            "issue_d": pd.to_datetime(["2016-01-01", "2016-02-01"]),
            "loan_status": ["Fully Paid", "Charged Off"],
            "term": [" 36 months", " 36 months"],
            "annual_inc": [60000.0, 80000.0],
            "home_ownership": ["RENT", "MORTGAGE"],
            "purpose": ["debt_consolidation", "credit_card"],
            "fico_range_low": [680.0, 700.0],
            "fico_range_high": [684.0, 704.0],
            "loan_amnt": [10000.0, 12000.0],
            "open_acc": [8.0, 11.0],
            "grade": ["B", "C"],
            "sub_grade": ["B2", "C1"],
            "int_rate": ["10.0%", "12.0%"],
            "installment": [320.0, 400.0],
        }
    )
    engineered = engineer_features(frame)

    numeric, categorical = select_feature_columns(engineered)
    selected = set(numeric + categorical)
    assert selected == {
        "annual_inc",
        "home_ownership",
        "purpose",
        "fico_range_low",
        "fico_range_high",
        "fico_mean",
    }

    numeric, categorical = select_feature_columns(
        engineered, include_grey_zone=True
    )
    selected_with_grey = set(numeric + categorical)
    assert {"grade", "sub_grade", "int_rate", "installment"} <= selected_with_grey
    assert "installment_to_monthly_inc" in selected_with_grey
    assert "open_acc" not in selected_with_grey
    assert "loan_to_income" not in selected_with_grey

    partial_lending_club = pd.DataFrame(
        {"loan_amnt": [10000.0], "annual_inc": [60000.0], "open_acc": [8.0]}
    )
    numeric, categorical = select_feature_columns(partial_lending_club)
    assert set(numeric + categorical) == {"annual_inc"}

    generic_frame = pd.DataFrame(
        {"amount": [1.0, 2.0], "income": [3.0, 4.0], "category": ["a", "b"]}
    )
    numeric, categorical = select_feature_columns(generic_frame)
    assert set(numeric) == {"amount", "income"}
    assert set(categorical) == {"category"}