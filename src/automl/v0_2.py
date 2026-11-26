"""AutoML v0.2 - Advanced algorithms. Step 3.2. Owner: M3.

    Limitation of v0.1 that motivated this version (docs/10_LIMITATIONS_LOG.md):
    L1.1  the linear families are saturated: 23-28 of 30 trials within 0.001 AP
          of the best, logreg and linear SVM rank loans alike (Spearman 0.995)
    L1.2  the single tree, the only non-linear family, is too unstable to use
          non-linearity: it loses to the linear models on both feature sets
    and two questions this version must answer:
    L1.4  does more capacity lift the approved feature set above 0.21?
    L1.3  does modelling interactions beat the lender's int_rate?
    plus the protocol gap it closes:
    L1.5  three seeds test nothing for convex models; here the seed drives the
          bootstrap and the row subsampling

    Families       random forest (bagging), LightGBM (boosting)
    Everything     else identical to v0.1: same blocks, folds, feature sets,
                   preprocessing, 30 TPE trials, references (doc 07 section 2.2)
    New reference  the best v0.1 model (logreg) on the same feature set and
                   seed, read from its saved validation probabilities: a new
                   version must beat its predecessor, not only the baseline.

Results and the limitations THIS version introduces go in
docs/10_LIMITATIONS_LOG.md.
"""

from __future__ import annotations

from typing import Any

from src.automl.experiment import compare_to_references, record_version
from src.automl.pipeline import run_automl
from src.models.classical import V0_2_MODELS
from src.utils.io import load_predictions

VERSION = "v0_2"
MODELS = V0_2_MODELS

# The predecessor every v0.2 model is compared with: the best v0.1 family on
# both feature sets (docs/10, v0.1 measured performance), from the recorded run.
PREVIOUS = {"version": "v0_1", "model": "logreg", "date": "20261126"}


def previous_scores(feature_set: str, seed: int) -> Any:
    """Validation probabilities of the v0.1 predecessor, same feature set and seed."""
    p = PREVIOUS
    return load_predictions(f"{p['version']}__{p['model']}-{feature_set}__seed{seed}__{p['date']}")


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
    probabilities to experiments/results/, one of each per model.
    """
    previous = previous_scores(feature_set, seed)
    if len(previous) != len(y_valid):
        raise ValueError("v0.1 predictions do not match the validation block; re-run v0.1 first.")
    refs = {**references, "v0_1": previous}

    results = run_automl(
        X_train, y_train, X_valid, y_valid, models=MODELS, cv=cv,
        n_trials=n_trials, metric="pr_auc", seed=seed, columns=columns,
    )
    for r in results.values():
        r["compare"] = compare_to_references(y_valid, r["p_valid"], refs, seed=seed)
    record_version(
        results, version=VERSION, feature_set=feature_set, columns=columns, seed=seed,
        n_trials=n_trials, date=date, overwrite=overwrite,
        comparisons={m: r["compare"] for m, r in results.items()},
    )
    return results
