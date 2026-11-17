"""Splitting protocol. Owner: Module 2.

Implements docs/04_LEARNING_TESTING_PLAN.md section 2. The protocol is frozen
there before any model is fitted; this file only enforces it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_split_column(df: pd.DataFrame) -> pd.DataFrame:
    """Tag every row as train / valid / test.

    Must call `leakage.assert_temporal_order` before returning, so an
    inconsistent configuration fails loudly instead of producing a silently
    wrong split.
    """
    raise NotImplementedError("TODO(M2)")


def split_frames(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (train, valid, test)."""
    raise NotImplementedError("TODO(M2)")


def rolling_origin_folds(df: pd.DataFrame, n_folds: int = 4, min_train_periods: int = 12):
    """Forward-chaining CV folds: training always precedes testing.

    The time-series analogue of KFold, usable as sklearn's `cv=`.

    Caveat to know before using it with an ensemble: these folds are NOT a
    partition of the data - the earliest periods never appear in a test fold.
    Some sklearn meta-estimators require a partition and will refuse.
    """
    raise NotImplementedError("TODO(M2)")


def split_report(df: pd.DataFrame) -> pd.DataFrame:
    """Rows, period range and target rate per split.

    A target rate that visibly drifts across splits is a feature of the report,
    not a problem: it is the evidence that the protocol was necessary.
    """
    raise NotImplementedError("TODO(M2)")
