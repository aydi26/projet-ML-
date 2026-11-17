"""Row-wise feature engineering. Owner: Module 1.

CONTRACT: every function here is a pure function of a single row. No means, no
quantiles, no vocabularies, no target statistics. If a transform needs to look
at other rows, it belongs in preprocessing.py, inside the Pipeline.

`tests/test_preprocessing.py` checks this contract by verifying that
transforming a frame row by row gives the same result as transforming it whole.
"""

from __future__ import annotations

import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all row-wise feature engineering.

    Each derived feature must appear in docs/01_DATA_DICTIONARY.md section 6
    with its formula and rationale.
    """
    raise NotImplementedError("TODO(M1)")


def select_feature_columns(
    df: pd.DataFrame,
    *,
    include_grey_zone: bool = True,
    max_cardinality: int = 60,
) -> tuple[list[str], list[str]]:
    """Return (numeric_columns, categorical_columns) for modelling.

    Must raise if any `config.LEAKY_COLUMNS` entry survives.

    `include_grey_zone=False` drops `config.GREY_ZONE_COLUMNS`. Run both
    variants and report both - it is a strong answer to a live what-if question.
    """
    raise NotImplementedError("TODO(M1)")
