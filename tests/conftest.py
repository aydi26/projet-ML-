"""Shared fixtures.

Tests run on synthetic data so they pass without the Kaggle download and can run
on every push. They are the evidence that the leakage vectors are controlled by
construction rather than by remembering to be careful.

Every test is currently skipped. **Remove the skip marker as you implement the
corresponding function** — a green suite of skipped tests proves nothing, and a
grader can see the difference.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SEED = 42


@pytest.fixture
def toy_timeseries() -> pd.DataFrame:
    """48 monthly periods with a drifting target rate and repeated entities.

    Deliberately contains the three things that break naive pipelines:
      - a time axis (so a shuffled split is wrong)
      - repeated `entity_id` values (so an ungrouped split leaks)
      - missing values and a skewed numeric column
    """
    rng = np.random.default_rng(SEED)
    periods = pd.period_range("2012-01", periods=48, freq="M")
    rows = []
    for i, p in enumerate(periods):
        drift = 0.15 + 0.004 * i          # target rate drifts across time
        for _ in range(60):
            income = float(rng.lognormal(10.8, 0.6))
            rows.append(
                {
                    "period": str(p),
                    "entity_id": int(rng.integers(0, 900)),   # repeats on purpose
                    "amount": float(rng.uniform(1_000, 35_000)),
                    "income": income,
                    "score": float(rng.normal(700, 40)),
                    "ratio_pct": f"{rng.uniform(0, 100):.1f}%",
                    "category": str(rng.choice(["a", "b", "c", "d"])),
                    "sparse": float(rng.normal()) if rng.random() > 0.35 else np.nan,
                    "target": int(rng.random() < drift),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def toy_leaky(toy_timeseries: pd.DataFrame) -> pd.DataFrame:
    """The same frame plus a column recorded after the outcome."""
    df = toy_timeseries.copy()
    df["recovery_amount"] = df["target"] * df["amount"] * 0.3
    return df
