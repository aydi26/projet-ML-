"""AutoML v0.1 - Standard AutoML. Step 2.5. Owner: M3.

    First version. Scope per the guidelines: data preparation, feature
    engineering, model selection across standard algorithms, hyperparameter
    optimisation.

    Data preparation     module-1 preprocessor inside every Pipeline
    Feature engineering  module-1 row-wise features + `decorrelate`, which
                         drops duplicate columns using training rows only
    Model selection      logistic regression, decision tree, linear SVM
    Hyperparameters      Optuna TPE, shared budget, rolling-origin folds

Results and the limitations THIS version introduces go in
docs/10_LIMITATIONS_LOG.md. No new version without a documented limitation of
the previous one.
"""

from __future__ import annotations

from typing import Any

from src.automl.experiment import compare_to_references, record_version
from src.automl.pipeline import run_automl
from src.models.classical import V0_1_MODELS

VERSION = "v0_1"
MODELS = V0_1_MODELS


def run(
    X_train,
    y_train,
    X_valid,
    y_valid,
    *,
    cv,
    n_trials: int,
    seed: int,
    columns: tuple[list[str], list[str]],
    feature_set: str,
    references: dict,
    date: str,
    overwrite: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run this version end to end and return its metrics.

    Writes a config to experiments/configs/ and metrics and validation
    probabilities to experiments/results/, one of each per model, so the
    numbers in the report are traceable.
    """
    results = run_automl(
        X_train, y_train, X_valid, y_valid, models=MODELS, cv=cv,
        n_trials=n_trials, metric="pr_auc", seed=seed, columns=columns,
    )
    for r in results.values():
        r["compare"] = compare_to_references(y_valid, r["p_valid"], references, seed=seed)
    record_version(
        results, version=VERSION, feature_set=feature_set, columns=columns, seed=seed,
        n_trials=n_trials, date=date, overwrite=overwrite,
        comparisons={m: r["compare"] for m, r in results.items()},
    )
    return results
