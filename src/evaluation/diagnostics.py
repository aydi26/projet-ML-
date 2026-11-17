"""Diagnostics and failure-mode analysis. Owner: Module 4.

Implements docs/07_EVALUATION_PROTOCOL.md section 4. The rubric asks you to
"analyze and critique your results", which needs more than one aggregate number
per model.
"""

from __future__ import annotations


def fit_gap(train_metrics: dict, valid_metrics: dict) -> dict:
    """Train vs validation gap, with a reading: overfit, underfit, or healthy."""
    raise NotImplementedError("TODO(M4)")


def learning_curve(estimator, X, y, *, cv, sizes):
    """Performance vs training-set size. Answers: would more data help?"""
    raise NotImplementedError("TODO(M4)")


def validation_curve(estimator, X, y, *, param_name, param_range, cv):
    """Performance vs one hyperparameter. Answers: is capacity the bottleneck?"""
    raise NotImplementedError("TODO(M4)")


def slice_performance(y_true, y_prob, slices):
    """Metric per segment of the data.

    A failure shared by every model points at the data or the problem; a
    failure specific to one model points at that model. That distinction is the
    critical analysis the rubric rewards.
    """
    raise NotImplementedError("TODO(M4)")


def perturbation_test(model, X, y, *, perturbation: str, magnitude: float):
    """Re-score under a controlled perturbation of the inputs.

    Criterion 6 asks you to predict pipeline behaviour under covariate shift,
    outliers and violated assumptions. Measuring the degradation beforehand
    beats guessing at the defense. Record results in
    docs/08_RISK_REGISTER.md section 2.1.
    """
    raise NotImplementedError("TODO(M4)")
