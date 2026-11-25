"""Baseline. Owner: Module 2.

Step 2.3 - "Implement your baseline solution, justify the model calibration".
Specification and results: docs/05_BASELINE_CARD.md.

Build this carefully. Every later improvement is measured against it, so a
baseline that is weak through carelessness inflates everything that follows -
and a grader who notices discounts the whole comparison.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import LEAKY_COLUMNS, SEED
from src.evaluation.calibration import fit_calibrator
from src.features.preprocessing import build_preprocessor
from src.validation.leakage import LeakageError


def _validate_binary_target(y, *, require_both_classes: bool = True) -> np.ndarray:
    labels = np.asarray(y).ravel()
    if labels.size == 0:
        raise ValueError("The training target is empty.")
    if pd.isna(labels).any():
        raise ValueError("The target contains missing labels.")
    unique = np.unique(labels)
    if not np.isin(unique, [0, 1]).all():
        raise ValueError(f"Expected a binary target encoded as 0/1; found {unique}.")
    if require_both_classes and unique.size != 2:
        raise ValueError("Training requires both target classes.")
    return labels


def build_trivial_baselines(X_train, y_train) -> dict[str, DummyClassifier]:
    """Majority-class and stratified-random references.

    These show why accuracy is uninformative under imbalance and establish the
    floor of the primary metric. The returned classifiers are fitted on train
    and can be evaluated on validation. Doc 05 section 1.
    """
    labels = _validate_binary_target(y_train)
    if len(X_train) != len(labels):
        raise ValueError("X_train and y_train must contain the same number of rows.")

    models = {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "stratified_random": DummyClassifier(
            strategy="stratified", random_state=SEED
        ),
    }
    for model in models.values():
        model.fit(X_train, labels)
    return models


def build_baseline(
    numeric: list[str],
    categorical: list[str],
    y_train=None,
    *,
    c: float = 1.0,
) -> Pipeline:
    """The reference model: interpretable, fast, well-understood failure modes.

    Returns an unfitted, leakage-safe logistic-regression Pipeline. ``numeric``
    and ``categorical`` must be explicitly approved feature lists; this builder
    does not select or certify feature availability.
    """
    numeric = list(numeric)
    categorical = list(categorical)
    features = numeric + categorical
    if not features:
        raise ValueError("At least one approved feature is required.")
    if len(features) != len(set(features)):
        raise ValueError("Feature names must be unique and non-overlapping.")
    leaky = sorted(set(features).intersection(LEAKY_COLUMNS))
    if leaky:
        raise LeakageError(f"Leaky columns requested for baseline: {leaky}")
    if not np.isfinite(c) or c <= 0:
        raise ValueError("c must be a finite positive regularization strength.")
    if y_train is not None:
        _validate_binary_target(y_train)

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric, categorical, scale=True)),
            (
                "classifier",
                LogisticRegression(
                    C=c,
                    solver="lbfgs",
                    class_weight=None,
                    max_iter=1000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def calibrate(
    estimator, X_valid, y_valid, method: str = "sigmoid"
) -> Callable[[np.ndarray], np.ndarray]:
    """Fit a calibration map on the VALIDATION set.

    Never on test: calibration is a model-selection decision, and fitting it on
    test contaminates every number reported afterwards. Returns a function that
    maps probabilities from ``estimator.predict_proba`` to calibrated values.

    Sigmoid calibration is strictly monotone and preserves ranking. Isotonic
    calibration can create ties, so ranking metrics may move slightly.
    """
    if not hasattr(estimator, "predict_proba"):
        raise TypeError("The baseline estimator must implement predict_proba().")
    if not hasattr(estimator, "classes_"):
        raise ValueError("Fit the estimator on the training data before calibration.")

    classes = list(estimator.classes_)
    if 1 not in classes:
        raise ValueError("The fitted estimator has no positive class labelled 1.")
    probabilities = np.asarray(estimator.predict_proba(X_valid), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(classes):
        raise ValueError("predict_proba returned an invalid probability matrix.")
    positive_probability = probabilities[:, classes.index(1)]
    return fit_calibrator(positive_probability, y_valid, method=method)
