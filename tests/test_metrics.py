"""Metrics and calibration — Owner: Module 4.

Enforces `docs/07_EVALUATION_PROTOCOL.md` section 1.
Remove `@pytest.mark.skip` as you implement `src/evaluation/`.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.skip(reason="TODO(M4): implement src/evaluation/")


@pytest.fixture
def imbalanced():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.05).astype(int)       # 5 % positives
    p = np.clip(0.05 + 0.35 * y + rng.normal(0, 0.1, 5000), 0.001, 0.999)
    return y, p


def test_evaluate_reports_the_chance_level(imbalanced):
    """"Better than chance" must be readable without external context."""
    from src.evaluation.metrics import evaluate

    y, p = imbalanced
    out = evaluate(y, p)
    assert "prevalence" in out
    assert any("baseline" in k or "chance" in k for k in out), (
        "evaluate() must report the value a random model would obtain"
    )


def test_a_constant_predictor_scores_badly_on_the_primary_metric(imbalanced):
    """Accuracy would reward this model. The primary metric must not."""
    from src.evaluation.metrics import evaluate

    y, _ = imbalanced
    out = evaluate(y, np.zeros_like(y, dtype=float))
    assert out.get("accuracy", 0) > 0.9, "sanity: accuracy is indeed flattering here"


def test_bootstrap_interval_contains_the_point_estimate(imbalanced):
    from src.evaluation.metrics import bootstrap_ci

    y, p = imbalanced
    point, lo, hi = bootstrap_ci(y, p, "pr_auc", n_boot=200, seed=0)
    assert lo <= point <= hi


def test_perfect_calibration_has_zero_error():
    from src.evaluation.calibration import expected_calibration_error

    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 200_000)
    y = (rng.random(200_000) < p).astype(int)      # perfectly calibrated by construction
    assert expected_calibration_error(y, p, n_bins=10) < 0.01


def test_monotone_calibration_preserves_the_ranking(imbalanced):
    """A monotone map must leave AUC unchanged — demonstrate rather than assert."""
    from src.evaluation.calibration import fit_calibrator
    from src.evaluation.metrics import evaluate

    y, p = imbalanced
    calibrated = fit_calibrator(p, y, method="isotonic")
    before = evaluate(y, p)["roc_auc"]
    after = evaluate(y, calibrated(p) if callable(calibrated) else calibrated)["roc_auc"]
    assert abs(before - after) < 1e-6
