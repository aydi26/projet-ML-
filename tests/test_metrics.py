"""Metrics and calibration — Owner: Module 4 (A).

Enforces `docs/07_EVALUATION_PROTOCOL.md` section 1.

These run for real: `src/evaluation/` depends only on (y_true, y_prob), so it
can be implemented and verified before the upstream pipeline exists.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.calibration import (
    calibration_table,
    expected_calibration_error,
    fit_calibrator,
    fit_temperature,
)
from src.evaluation.metrics import bootstrap_ci, compare, comparison_table, evaluate


@pytest.fixture
def imbalanced():
    """5 % positives, with a usable but imperfect score."""
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.05).astype(int)
    p = np.clip(0.05 + 0.35 * y + rng.normal(0, 0.1, 5000), 0.001, 0.999)
    return y, p


# --- evaluate ---------------------------------------------------------------
def test_evaluate_reports_the_chance_level(imbalanced):
    """"Better than chance" must be readable without external context."""
    y, p = imbalanced
    out = evaluate(y, p)
    assert out["prevalence"] == pytest.approx(y.mean())
    assert out["pr_auc_chance"] == pytest.approx(y.mean())
    assert out["roc_auc_chance"] == 0.5


def test_accuracy_is_flattering_under_imbalance(imbalanced):
    """The reason accuracy is not the headline metric.

    A model that always predicts the majority class is useless, yet scores
    above 90 % accuracy here. Its PR-AUC, by contrast, sits at chance.
    """
    y, _ = imbalanced
    out = evaluate(y, np.zeros_like(y, dtype=float))
    assert out["accuracy"] > 0.9
    assert out["recall"] == 0.0           # it never finds a single positive
    assert out["pr_auc"] == pytest.approx(out["pr_auc_chance"], abs=1e-9)


def test_evaluate_rejects_logits(imbalanced):
    """Passing raw scores instead of probabilities must fail loudly.

    Silently treating a logit as a probability produces a plausible-looking
    Brier score and a meaningless ECE.
    """
    y, p = imbalanced
    with pytest.raises(ValueError, match="probabilities"):
        evaluate(y, np.log(p / (1 - p)))


def test_evaluate_rejects_predict_proba_matrix(imbalanced):
    """The classic slip: forgetting the [:, 1] column."""
    y, p = imbalanced
    with pytest.raises(ValueError, match="shape"):
        evaluate(y, np.column_stack([1 - p, p]))


def test_threshold_changes_only_hard_metrics(imbalanced):
    y, p = imbalanced
    low, high = evaluate(y, p, threshold=0.1), evaluate(y, p, threshold=0.9)
    assert low["pr_auc"] == pytest.approx(high["pr_auc"])   # ranking unaffected
    assert low["recall"] >= high["recall"]                  # looser threshold catches more


# --- uncertainty ------------------------------------------------------------
def test_bootstrap_interval_contains_the_point_estimate(imbalanced):
    y, p = imbalanced
    point, lo, hi = bootstrap_ci(y, p, "pr_auc", n_boot=200, seed=0)
    assert lo <= point <= hi


def test_bootstrap_is_reproducible(imbalanced):
    y, p = imbalanced
    assert bootstrap_ci(y, p, "pr_auc", n_boot=100, seed=7) == bootstrap_ci(
        y, p, "pr_auc", n_boot=100, seed=7
    )


def test_compare_detects_a_real_difference(imbalanced):
    """A clearly better model must produce an interval excluding zero."""
    y, p = imbalanced
    rng = np.random.default_rng(1)
    worse = np.clip(p + rng.normal(0, 0.3, p.size), 0.001, 0.999)  # noisier ranking
    out = compare(y, p, worse, metric="pr_auc", n_boot=300, seed=0)
    assert out["difference"] > 0
    assert out["excludes_zero"]


def test_compare_finds_no_difference_between_identical_models(imbalanced):
    """Identical predictions must not be declared different."""
    y, p = imbalanced
    out = compare(y, p, p.copy(), metric="pr_auc", n_boot=200, seed=0)
    assert out["difference"] == pytest.approx(0.0, abs=1e-12)
    assert not out["excludes_zero"]


def test_compare_orients_lower_is_better_metrics(imbalanced):
    """For Brier, a lower score is better, so the sign must be flipped."""
    y, p = imbalanced
    rng = np.random.default_rng(2)
    worse = np.clip(p + rng.normal(0, 0.3, p.size), 0.001, 0.999)
    out = compare(y, p, worse, metric="brier", n_boot=200, seed=0)
    assert out["difference"] > 0, "the better-calibrated model must score positive"


@pytest.mark.parametrize("ties", [False, True])
def test_fast_resampled_ap_equals_sklearn(ties):
    """The presorted weighted AP must equal sklearn's AP on the same resample.

    `ties=True` mimics the lender's grade: seven distinct scores, so almost every
    row is tied, and some tie groups are absent from a given resample.
    """
    from sklearn.metrics import average_precision_score

    from src.evaluation.metrics import _resampler

    rng = np.random.default_rng(3)
    n = 5_000
    y = (rng.random(n) < 0.15).astype(int)
    p = rng.integers(0, 7, n) / 6 if ties else np.clip(rng.random(n) * 0.6 + y * 0.2, 0, 1)
    fast = _resampler("pr_auc", y, p)
    for _ in range(25):
        idx = rng.integers(0, n, n)
        assert fast(idx) == pytest.approx(average_precision_score(y[idx], p[idx]), abs=1e-12)


def test_comparison_table_ranks_by_pr_auc(imbalanced):
    y, p = imbalanced
    table = comparison_table(
        {"good": evaluate(y, p), "useless": evaluate(y, np.full_like(p, 0.05))}
    )
    assert list(table["model"])[0] == "good"


# --- calibration ------------------------------------------------------------
def test_perfect_calibration_has_near_zero_error():
    """y ~ Bernoulli(p) is calibrated by construction."""
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 200_000)
    y = (rng.random(200_000) < p).astype(int)
    assert expected_calibration_error(y, p, n_bins=10) < 0.01


def test_overconfident_model_has_large_error():
    """Pushing probabilities towards 0 and 1 must be detected."""
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1, 50_000)
    y = (rng.random(50_000) < p).astype(int)
    overconfident = np.clip((p - 0.5) * 3 + 0.5, 0.0, 1.0)
    assert expected_calibration_error(y, overconfident) > expected_calibration_error(y, p)


def test_calibration_table_covers_every_row(imbalanced):
    y, p = imbalanced
    assert calibration_table(y, p, n_bins=10)["n"].sum() == y.size


def test_strictly_monotone_calibration_preserves_the_ranking(imbalanced):
    """Platt scaling is STRICTLY monotone, so AUC is unchanged exactly.

    This is the claim to make in the report: calibration fixes the probability
    without touching the ordering, so Brier and ECE improve while AUC does not
    move.
    """
    y, p = imbalanced
    calibrate = fit_calibrator(p, y, method="sigmoid")
    before, after = evaluate(y, p), evaluate(y, calibrate(p))
    assert after["roc_auc"] == pytest.approx(before["roc_auc"], abs=1e-9)
    assert after["pr_auc"] == pytest.approx(before["pr_auc"], abs=1e-9)
    assert after["brier"] <= before["brier"] + 1e-9


def test_isotonic_calibration_introduces_ties(imbalanced):
    """Isotonic is only WEAKLY monotone — a subtlety worth knowing.

    It maps distinct scores onto shared plateaus. Those ties count as half a
    concordant pair, so ROC-AUC moves slightly. Isotonic usually calibrates
    better than Platt, but "AUC is unchanged" is then only approximately true —
    do not assert the strict version in the report.
    """
    y, p = imbalanced
    calibrate = fit_calibrator(p, y, method="isotonic")
    calibrated = calibrate(p)
    assert len(np.unique(calibrated)) < len(np.unique(p)), "expected plateaus"
    assert evaluate(y, calibrated)["roc_auc"] == pytest.approx(
        evaluate(y, p)["roc_auc"], abs=0.02
    )


def test_temperature_above_one_for_an_overconfident_model():
    """T > 1 is the signature of over-confidence (Guo et al., 2017)."""
    rng = np.random.default_rng(3)
    p = rng.uniform(0.001, 0.999, 20_000)
    y = (rng.random(20_000) < p).astype(int)
    logits = np.log(p / (1 - p))
    assert fit_temperature(logits * 3.0, y) > 1.0      # inflated logits
    assert fit_temperature(logits, y) == pytest.approx(1.0, abs=0.15)


def test_calibrator_rejects_an_unknown_method(imbalanced):
    y, p = imbalanced
    with pytest.raises(ValueError, match="Unknown method"):
        fit_calibrator(p, y, method="magic")
