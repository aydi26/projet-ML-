"""Diagnostics — Owner: Module 4 (A).

Covers the two pure functions of `src/evaluation/diagnostics.py`. The three
remaining ones (learning_curve, validation_curve, perturbation_test) need a
fitted estimator and stay blocked until module 3 delivers one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.diagnostics import fit_gap, slice_performance
from src.evaluation.metrics import evaluate


def _metrics(pr_auc: float, chance: float = 0.05) -> dict:
    return {"pr_auc": pr_auc, "pr_auc_chance": chance}


# --- fit_gap ----------------------------------------------------------------
def test_large_gap_reads_as_overfitting():
    out = fit_gap(_metrics(0.80), _metrics(0.40))
    assert out["gap"] == pytest.approx(0.40)
    assert "overfit" in out["reading"]


def test_chance_level_validation_reads_as_underfitting():
    """Checked BEFORE the gap: a model at chance on both sets has not overfitted."""
    out = fit_gap(_metrics(0.06), _metrics(0.055))
    assert "underfit" in out["reading"]


def test_underfitting_wins_over_a_large_gap():
    """Even with a big gap, chance-level validation is the more useful diagnosis."""
    out = fit_gap(_metrics(0.90), _metrics(0.055))
    assert "underfit" in out["reading"]


def test_healthy_model_is_reported_as_such():
    out = fit_gap(_metrics(0.42), _metrics(0.40))
    assert "healthy" in out["reading"]


def test_validation_above_training_is_flagged_as_suspicious():
    """Usually a leak in the validation path, not good news."""
    out = fit_gap(_metrics(0.30), _metrics(0.50))
    assert "leak" in out["reading"]


# --- slice_performance ------------------------------------------------------
@pytest.fixture
def sliced():
    rng = np.random.default_rng(0)
    n = 1200
    y = (rng.random(n) < 0.2).astype(int)
    p = np.clip(0.2 + 0.5 * y + rng.normal(0, 0.15, n), 0.001, 0.999)
    groups = pd.Series(rng.choice(["a", "b", "c"], n))
    return y, p, groups


def test_slice_rows_sum_to_the_whole(sliced):
    y, p, g = sliced
    assert slice_performance(y, p, g)["n"].sum() == y.size


def test_every_slice_is_reported(sliced):
    y, p, g = sliced
    assert set(slice_performance(y, p, g)["slice"]) == set(g.unique())


def test_single_class_slice_is_flagged_not_silently_nan():
    """A slice with no positives has no defined PR-AUC — say so explicitly."""
    y = np.array([0, 0, 0, 0, 1, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.1, 0.3, 0.8, 0.7, 0.2, 0.9])
    g = pd.Series(["empty"] * 4 + ["mixed"] * 4)

    out = slice_performance(y, p, g, min_size=1).set_index("slice")
    assert not out.loc["empty", "reliable"]
    assert np.isnan(out.loc["empty", "pr_auc"])
    assert out.loc["mixed", "reliable"]


def test_small_slices_are_flagged_as_unreliable(sliced):
    y, p, g = sliced
    g = g.copy()
    g.iloc[:5] = "tiny"
    out = slice_performance(y, p, g, min_size=50).set_index("slice")
    assert not out.loc["tiny", "reliable"]


def test_slice_scores_match_a_manual_computation(sliced):
    """The per-slice number must be the metric computed on exactly those rows."""
    y, p, g = sliced
    out = slice_performance(y, p, g).set_index("slice")
    mask = (g == "a").to_numpy()
    assert out.loc["a", "pr_auc"] == pytest.approx(evaluate(y[mask], p[mask])["pr_auc"])


def test_length_mismatch_is_rejected(sliced):
    y, p, g = sliced
    with pytest.raises(ValueError, match="length mismatch"):
        slice_performance(y, p, g[:-10])
