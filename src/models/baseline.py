"""Baseline. Owner: Module 2.

Step 2.3 - "Implement your baseline solution, justify the model calibration".
Specification and results: docs/05_BASELINE_CARD.md.

Build this carefully. Every later improvement is measured against it, so a
baseline that is weak through carelessness inflates everything that follows -
and a grader who notices discounts the whole comparison.
"""

from __future__ import annotations


def build_trivial_baselines(y_train):
    """Majority-class and stratified-random references.

    These show why accuracy is uninformative under imbalance and establish the
    floor of the primary metric. Doc 05 section 1.
    """
    raise NotImplementedError("TODO(M2)")


def build_baseline(numeric: list[str], categorical: list[str], y_train=None):
    """The reference model: interpretable, fast, well-understood failure modes.

    Every hyperparameter must be justified in doc 05 section 2.1.
    """
    raise NotImplementedError("TODO(M2)")


def calibrate(estimator, X_valid, y_valid, method: str = "isotonic"):
    """Fit a calibration map on the VALIDATION set.

    Never on test: calibration is a model-selection decision, and fitting it on
    test contaminates every number reported afterwards.

    Monotone methods leave the ranking - and therefore AUC - unchanged while
    improving Brier and ECE. Show that in the report rather than asserting it.
    """
    raise NotImplementedError("TODO(M2)")
