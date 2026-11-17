"""Leakage guards. Owner: Module 2.

The brief caps the technical grade at 10/20 for uncaught leakage. Rather than
relying on anyone remembering the rules, they are encoded as assertions called
from every notebook and re-run by pytest.

One function per vector of docs/04_LEARNING_TESTING_PLAN.md section 5.
"""

from __future__ import annotations

import pandas as pd


class LeakageError(AssertionError):
    """Raised when a guard fails. Never catch this - fix the pipeline."""


def assert_no_leaky_columns(df: pd.DataFrame, *, context: str = "") -> None:
    """Vector 1 - no post-outcome column may reach the model."""
    raise NotImplementedError("TODO(M2)")


def assert_temporal_order(train_dates, valid_dates, test_dates) -> None:
    """Vector 2 - train strictly precedes valid, which strictly precedes test.

    This is the guard a shuffled split fails. Must also fail loudly when a
    split is empty, rather than comparing against a NaN.
    """
    raise NotImplementedError("TODO(M2)")


def assert_fitted_on_train_only(estimator, n_train: int) -> None:
    """Vector 3 - a fitted transformer must not have seen more than n_train rows.

    Many sklearn transformers expose `n_samples_seen_`, which makes the
    violation provable rather than a matter of trust.
    """
    raise NotImplementedError("TODO(M2)")


def assert_no_group_overlap(train_groups, test_groups) -> None:
    """Vector 4 - the same entity must not appear on both sides of a split."""
    raise NotImplementedError("TODO(M2)")


def assert_no_duplicate_rows_across_splits(df: pd.DataFrame, subset=None) -> None:
    """Vector 8 - identical rows split across train and test inflate scores."""
    raise NotImplementedError("TODO(M2)")


def leakage_report(df: pd.DataFrame) -> pd.DataFrame:
    """Audit table of blacklisted columns still present. Evidence for AI_AUDIT."""
    raise NotImplementedError("TODO(M2)")
