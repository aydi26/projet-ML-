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


# ===========================================================================
# Learning and validation curves, perturbations — Owner: Module 4
# ===========================================================================
@pytest.fixture
def forward_chained():
    """A frame with a learnable signal and four forward-chained folds."""
    rng = np.random.default_rng(3)
    n = 2400
    X = pd.DataFrame({
        "a": rng.normal(size=n),
        "b": rng.normal(size=n),
    })
    y = (rng.random(n) < 1 / (1 + np.exp(-(0.9 * X["a"] - 0.6 * X["b"])))).astype(int)
    folds = [
        (np.arange(0, 600 + 300 * k), np.arange(600 + 300 * k, 900 + 300 * k))
        for k in range(4)
    ]
    return X, y, folds


def _logreg():
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(max_iter=500)


def test_learning_curve_reports_one_row_per_size(forward_chained):
    from src.evaluation.diagnostics import learning_curve

    X, y, folds = forward_chained
    curve = learning_curve(_logreg(), X, y, cv=folds, sizes=[0.25, 0.5, 1.0])
    assert list(curve["size_fraction"]) == [0.25, 0.5, 1.0]
    assert (curve["n_train_mean"].diff().dropna() > 0).all()
    assert (curve["n_folds"] == len(folds)).all()


def test_learning_curve_keeps_the_most_recent_rows(forward_chained):
    """Forward-chained folds make "half the data" mean the recent half.

    A random subsample would answer a different question — sparser history
    rather than shorter history — and would flatter the curve.
    """
    from src.evaluation.diagnostics import learning_curve

    X, y, folds = forward_chained
    seen = {}

    class Recorder:
        def get_params(self, deep=True):
            return {}

        def set_params(self, **kw):
            return self

        def fit(self, X_fit, y_fit):
            seen["first_index"] = X_fit.index[0]
            self.classes_ = np.array([0, 1])
            return self

        def predict_proba(self, X_score):
            return np.column_stack([np.full(len(X_score), 0.5)] * 2)

    learning_curve(Recorder(), X, y, cv=folds[:1], sizes=[0.5])
    # Fold 0 trains on rows 0..599; the recent half starts at 300, not at 0.
    assert seen["first_index"] == 300


def test_learning_curve_rejects_a_size_outside_the_unit_interval(forward_chained):
    from src.evaluation.diagnostics import learning_curve

    X, y, folds = forward_chained
    with pytest.raises(ValueError, match="fractions"):
        learning_curve(_logreg(), X, y, cv=folds, sizes=[1.5])


def test_validation_curve_reports_both_sides_and_the_gap(forward_chained):
    from src.evaluation.diagnostics import validation_curve

    X, y, folds = forward_chained
    curve = validation_curve(
        _logreg(), X, y, param_name="C", param_range=[0.001, 1.0], cv=folds
    )
    assert set(curve.columns) == {"C", "train_mean", "valid_mean", "valid_std", "gap"}
    assert np.allclose(curve["gap"], curve["train_mean"] - curve["valid_mean"])
    assert len(curve) == 2 and curve["valid_std"].ge(0).all()
    # On two informative features the penalty barely matters: validation moves
    # by 1.4e-5 between C = 0.001 and C = 1. That flat shape IS the reading the
    # docstring describes - this knob is not the bottleneck - so the test
    # asserts the flatness rather than an ordering that does not exist.
    assert abs(curve["valid_mean"].diff().iloc[-1]) < 1e-3


def test_a_model_that_ignores_its_input_does_not_degrade(forward_chained):
    """Sanity check on the perturbation harness itself."""
    from src.evaluation.diagnostics import perturbation_test

    X, y, _ = forward_chained
    constant = lambda frame: np.full(len(frame), 0.3)  # noqa: E731
    out = perturbation_test(constant, X, y, perturbation="shift", magnitude=2.0)
    assert out["drop"] == pytest.approx(0.0, abs=1e-12)


def test_a_uniform_shift_spares_the_ranking_and_wrecks_the_probabilities(forward_chained):
    """The finding this function exists to surface.

    Adding a constant to every row moves a linear model's logits by a constant,
    so the ordering is untouched and average precision does not move. The
    probabilities are badly wrong all the same. A perturbation report that
    quoted only a ranking metric would call covariate shift harmless.
    """
    from src.evaluation.diagnostics import perturbation_test

    X, y, _ = forward_chained
    model = _logreg().fit(X, y)
    out = perturbation_test(model, X, y, perturbation="shift", magnitude=3.0)
    assert out["drop"] == pytest.approx(0.0, abs=1e-9)
    # Measured: Brier 0.1973 -> 0.2116 at three sigma while average precision
    # does not move at all. The two coefficients have opposite signs, so the
    # net logit shift is modest; the asymmetry between the metrics is the
    # point, not its size.
    assert out["brier_increase"] > 0.01


def test_noise_degrades_the_ranking_itself(forward_chained):
    from src.evaluation.diagnostics import perturbation_test

    X, y, _ = forward_chained
    model = _logreg().fit(X, y)
    out = perturbation_test(model, X, y, perturbation="noise", magnitude=2.0)
    assert out["pr_auc_before"] > out["pr_auc_after"]
    assert out["relative_drop"] > 0


def test_missing_perturbation_blanks_values_without_crashing(forward_chained):
    from src.evaluation.diagnostics import perturbation_test
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    X, y, _ = forward_chained
    model = Pipeline([("impute", SimpleImputer()), ("clf", _logreg())]).fit(X, y)
    out = perturbation_test(model, X, y, perturbation="missing", magnitude=0.5)
    assert out["n_columns_perturbed"] == 2
    assert np.isfinite(out["pr_auc_after"])


def test_an_unknown_perturbation_is_refused(forward_chained):
    from src.evaluation.diagnostics import perturbation_test

    X, y, _ = forward_chained
    with pytest.raises(ValueError, match="Unknown perturbation"):
        perturbation_test(_logreg().fit(X, y), X, y, perturbation="rotate", magnitude=1.0)
