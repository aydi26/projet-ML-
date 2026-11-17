"""Cohort construction. Owner: Module 1.

The cohort is the population the model is valid for. Every filter changes that
population and must be justified in docs/01_DATA_DICTIONARY.md section 3.2.

The trap to avoid: filtering on an outcome column without controlling for how
long each observation had to produce an outcome. That produces survivorship /
censoring bias - "not yet positive" silently becomes "negative".
"""

from __future__ import annotations

import pandas as pd


def build_cohort(*, force: bool = False, keep_leaky: bool = False) -> pd.DataFrame:
    """Build and cache the modelling cohort.

    Parameters
    ----------
    force
        Rebuild even if a cached version exists.
    keep_leaky
        Keep post-outcome columns. ONLY for the module-1 demonstration that
        quantifies how much leakage inflates the score. Never for a reported
        result.

    Must: apply `config.COHORT_FILTERS`, derive `config.TARGET`, drop
    `config.LEAKY_COLUMNS` unless `keep_leaky`, and cache to data/interim/.
    """
    raise NotImplementedError("TODO(M1)")


def load_cohort() -> pd.DataFrame:
    """Load the cached cohort, building it on first call."""
    raise NotImplementedError("TODO(M1)")


def cohort_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Volume and target rate per period - the first table of the report."""
    raise NotImplementedError("TODO(M1)")


def filter_audit() -> pd.DataFrame:
    """Rows before/after each filter, for doc 01 section 3.2.

    A filter that removes 60% of the data needs a stronger justification than
    one that removes 0.5%, so report the counts rather than just the rules.
    """
    raise NotImplementedError("TODO(M1)")
