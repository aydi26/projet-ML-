"""Cohort construction. Owner: Module 1.

The cohort is the population the model is valid for. Every filter changes that
population and must be justified in docs/01_DATA_DICTIONARY.md section 3.2.
"""

from __future__ import annotations

import pandas as pd

from src.config import (
    COHORT_FILTERS,
    DATA_INTERIM,
    LEAKY_COLUMNS,
    NEGATIVE_LABELS,
    POSITIVE_LABELS,
    TARGET,
)
from src.data.loading import _raw_path, raw_columns

COHORT_CACHE = DATA_INTERIM / "cohort.parquet"
AUDIT_CACHE = DATA_INTERIM / "filter_audit.parquet"


def build_cohort(*, force: bool = False, keep_leaky: bool = False) -> pd.DataFrame:
    """Build and cache the modelling cohort."""
    if COHORT_CACHE.exists() and not force and not keep_leaky:
        return pd.read_parquet(COHORT_CACHE)

    DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    available_cols = set(raw_columns())
    leaky_set = set(LEAKY_COLUMNS)

    usecols = (
        list(available_cols)
        if keep_leaky
        else [c for c in available_cols if c not in leaky_set]
    )

    counts = {"raw": 0, "after_term": 0, "after_app_type": 0, "after_terminal_status": 0}
    chunks: list[pd.DataFrame] = []

    for chunk in pd.read_csv(
        _raw_path(),
        usecols=usecols,
        dtype={"id": "string"},
        chunksize=200_000,
        low_memory=False,
    ):
        counts["raw"] += len(chunk)

        if "term" in chunk.columns and "term" in COHORT_FILTERS:
            chunk = chunk[chunk["term"] == COHORT_FILTERS["term"]]
        counts["after_term"] += len(chunk)

        if "application_type" in chunk.columns and "application_type" in COHORT_FILTERS:
            chunk = chunk[chunk["application_type"] == COHORT_FILTERS["application_type"]]
        counts["after_app_type"] += len(chunk)

        valid_statuses = set(POSITIVE_LABELS + NEGATIVE_LABELS)
        chunk = chunk[chunk["loan_status"].isin(valid_statuses)].copy()
        counts["after_terminal_status"] += len(chunk)

        chunk[TARGET] = chunk["loan_status"].isin(POSITIVE_LABELS).astype("int8")
        if "issue_d" in chunk.columns:
            chunk["issue_d"] = pd.to_datetime(chunk["issue_d"], format="%b-%Y", errors="coerce")

        chunks.append(chunk)

    cohort = pd.concat(chunks, ignore_index=True)

    audit_df = pd.DataFrame(
        [
            {
                "filter": "1. Term == 36 months",
                "rows_before": counts["raw"],
                "rows_after": counts["after_term"],
                "bias_introduced": "Excludes 60-month loans (larger amounts, higher default sensitivity).",
            },
            {
                "filter": "2. Application type == Individual",
                "rows_before": counts["after_term"],
                "rows_after": counts["after_app_type"],
                "bias_introduced": "Excludes co-signed joint applications (~3% of loans).",
            },
            {
                "filter": "3. Terminal status (Fully Paid / Charged Off / Default)",
                "rows_before": counts["after_app_type"],
                "rows_after": counts["after_terminal_status"],
                "bias_introduced": "Removes right-censored Current/Late loans; recent vintages over-represent early defaults.",
            },
        ]
    )
    audit_df.to_parquet(AUDIT_CACHE, index=False)

    if not keep_leaky:
        cohort.to_parquet(COHORT_CACHE, index=False)

    return cohort


def load_cohort() -> pd.DataFrame:
    """Load the cached cohort, building it on first call."""
    if COHORT_CACHE.exists():
        return pd.read_parquet(COHORT_CACHE)
    return build_cohort()


def cohort_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Volume and target rate per period - the first table of the report."""
    period_col = "issue_d" if "issue_d" in df.columns else "period"
    s_period = (
        df[period_col].dt.to_period("Y").astype(str)
        if pd.api.types.is_datetime64_any_dtype(df[period_col])
        else df[period_col].astype(str)
    )
    return (
        df.assign(_period=s_period)
        .groupby("_period", as_index=False)
        .agg(n_loans=(TARGET, "count"), n_defaults=(TARGET, "sum"), default_rate=(TARGET, "mean"))
        .rename(columns={"_period": "period"})
    )


def filter_audit() -> pd.DataFrame:
    """Rows before/after each filter, for doc 01 section 3.2."""
    if not AUDIT_CACHE.exists():
        build_cohort()
    return pd.read_parquet(AUDIT_CACHE)