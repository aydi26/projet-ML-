"""Row-wise feature engineering. Owner: Module 1.

CONTRACT: every function here is a pure function of a single row. No means, no
quantiles, no vocabularies, no target statistics. If a transform needs to look
at other rows, it belongs in preprocessing.py, inside the Pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    GREY_ZONE_COLUMNS,
    LEAKY_COLUMNS,
    META_COLUMNS,
    ORIGINATION_COLUMNS,
    REDUNDANT_COLUMNS,
)
from src.validation.leakage import LeakageError


def _parse_pct(series: pd.Series) -> pd.Series:
    """Parse percentage strings like '13.5%' into floats (0.135) safely across pandas dtypes."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = series.astype("string").str.strip().str.rstrip("%")
    return pd.to_numeric(cleaned, errors="coerce") / 100.0


def _parse_emp_length(series: pd.Series) -> pd.Series:
    """Map employment length strings ('< 1 year', '10+ years') to numeric years."""
    s = series.astype("string").str.strip().str.lower()
    s = s.str.replace("< 1 year", "0.5", regex=False)
    s = s.str.replace("10+ years", "10", regex=False)
    s = s.str.extract(r"(\d+\.?\d*)", expand=False)
    return pd.to_numeric(s, errors="coerce")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all row-wise feature engineering."""
    out = df.copy()

    # 1. Percentage string parsing (handles Lending Club int_rate/revol_util & toy_timeseries ratio_pct)
    for col in ["int_rate", "revol_util", "ratio_pct"]:
        if col in out.columns:
            out[col] = _parse_pct(out[col])

    # 2. Employment length ordinal parsing
    if "emp_length" in out.columns:
        out["emp_length_num"] = _parse_emp_length(out["emp_length"])

    # 3. Credit history length in months at origination (issue_d - earliest_cr_line)
    if "issue_d" in out.columns and "earliest_cr_line" in out.columns:
        # An explicit format keeps this row-wise. Without one, pandas infers
        # the format from the whole column, so a row's output would depend on
        # the other rows in the batch - which the module contract forbids.
        issue = (
            out["issue_d"]
            if pd.api.types.is_datetime64_any_dtype(out["issue_d"])
            else pd.to_datetime(out["issue_d"], format="%b-%Y", errors="coerce")
        )
        earliest = pd.to_datetime(out["earliest_cr_line"], format="%b-%Y", errors="coerce")
        out["credit_history_months"] = (
            (issue.dt.year - earliest.dt.year) * 12 + (issue.dt.month - earliest.dt.month)
        ).astype(float)

    # 4. Row-wise financial ratios (Lending Club & toy_timeseries compatible)
    if "loan_amnt" in out.columns and "annual_inc" in out.columns:
        out["loan_to_income"] = out["loan_amnt"] / (out["annual_inc"].clip(lower=0) + 1.0)
    elif "amount" in out.columns and "income" in out.columns:
        out["loan_to_income"] = out["amount"] / (out["income"].clip(lower=0) + 1.0)

    if "installment" in out.columns and "annual_inc" in out.columns:
        out["installment_to_monthly_inc"] = out["installment"] / (
            (out["annual_inc"].clip(lower=0) / 12.0) + 1.0
        )

    if "fico_range_low" in out.columns and "fico_range_high" in out.columns:
        out["fico_mean"] = 0.5 * (out["fico_range_low"] + out["fico_range_high"])

    if "open_acc" in out.columns and "total_acc" in out.columns:
        out["open_to_total_acc"] = out["open_acc"] / out["total_acc"].replace(0, np.nan)

    # 5. Missingness indicators for informative sparse fields
    for col in ["mths_since_last_delinq", "mths_since_last_record", "sparse"]:
        if col in out.columns:
            out[f"{col}_isna"] = out[col].isna().astype("int8")

    return out


def select_feature_columns(
    df: pd.DataFrame,
    *,
    include_grey_zone: bool = False,
    max_cardinality: int = 60,
) -> tuple[list[str], list[str]]:
    """Return (numeric_columns, categorical_columns) for modelling.

    Raises LeakageError if any `config.LEAKY_COLUMNS` entry is present in `df`.
    Lending Club frames are restricted to the documented origination allowlist;
    scorecard and loan-term fields require an explicit sensitivity opt-in.
    """
    present_leaky = sorted(set(df.columns).intersection(LEAKY_COLUMNS))
    if present_leaky:
        raise LeakageError(f"Blacklisted leaky columns present in frame: {present_leaky}")

    # `funded_amnt` used to be listed here, but it is dropped as redundant
    # before this point, so it could never identify the dataset.
    lending_club_markers = {
        "application_type",
        "grade",
        "issue_d",
        "loan_amnt",
        "loan_status",
        "member_id",
        "term",
    }
    is_lending_club = bool(lending_club_markers.intersection(df.columns))
    allowed_lending_club = set(ORIGINATION_COLUMNS)
    allowed_derived = {"fico_mean"}
    if include_grey_zone:
        allowed_lending_club |= set(GREY_ZONE_COLUMNS)
        allowed_derived.add("installment_to_monthly_inc")

    excluded = (
        set(META_COLUMNS)
        | set(REDUNDANT_COLUMNS)
        # free text, identifiers and geography: `addr_state`/`zip_code` are
        # proxies for protected attributes (docs/00 section 3), so they stay
        # out of the default set and enter only through a declared fairness run.
        | {"earliest_cr_line", "emp_length", "title", "desc", "zip_code", "addr_state", "emp_title"}
    )
    if not include_grey_zone:
        excluded |= set(GREY_ZONE_COLUMNS)

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in df.columns:
        if col in excluded:
            continue
        if (
            is_lending_club
            and col not in allowed_lending_club
            and col not in allowed_derived
        ):
            continue
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            numeric_cols.append(col)
        else:
            if df[col].nunique(dropna=True) <= max_cardinality:
                categorical_cols.append(col)

    return numeric_cols, categorical_cols