"""Exhaustive grid search on the v0.1 baselines, as a check on the TPE search. Owner: Module 3.

Every AutoML version tunes its families with Optuna TPE, 30 trials over the
four rolling-origin folds (src/automl/pipeline.py, doc 07 section 2.1). The
course labs establish a baseline's configuration with an exhaustive
GridSearchCV. This module runs that grid on the two v0.1 families whose space
is small enough for a grid to be dense, and answers one question:

    does the exhaustive grid find the configuration TPE found?

It changes no version, no winner and no recorded result.

Why a grid only here, and TPE everywhere else:
  - logreg has one knob (C) and the tree three; a grid over them costs 13 and
    50 configurations. LightGBM has five knobs: four values each is already
    1,024 configurations, 34 times the 30-trial budget, and four values per
    knob is too coarse to find its optimum anyway.
  - The equal-budget rule (doc 07 section 2.1) is in trials. A grid's size
    depends on the number of knobs, so it would give each family a different
    budget.

Identical to the TPE objective, by construction:
  - the same pipeline (classical.build_model), so preprocessing is refitted
    inside every fold;
  - the same folds, passed to GridSearchCV as explicit (train, valid) index
    pairs. GridSearchCV accepts folds that are not a partition of the rows,
    unlike StackingClassifier;
  - the same score: average precision of P(y = 1), the mean over the folds.
    The scorer calls the same `_positive_proba` as `cross_validate`, so
    LogisticRegression is not scored through decision_function instead;
  - the winner refitted on the whole training block (`refit=True`), as
    run_automl does.
A test checks that a grid point's mean score equals `cross_validate` on the
same configuration.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV

from src.automl.pipeline import _check_folds, _positive_proba
from src.models.classical import build_model, default_search_space

# Values inside the TPE space of src/models/classical.py (_SPACES), so the grid
# searches the same region as TPE; a test enforces the bounds.
#   logreg         C: 13 values, two per decade, 1e-4 ... 1e2
#   decision_tree  depth x leaf size x criterion = 5 x 5 x 2 = 50; the leaf
#                  sizes are spread on a log scale, as TPE samples them
GRIDS: dict[str, dict[str, list]] = {
    "logreg": {
        "C": np.logspace(-4, 2, 13).tolist(),
    },
    "decision_tree": {
        "max_depth": [4, 8, 12, 16, 20],
        "min_samples_leaf": [20, 100, 500, 1_000, 5_000],
        "criterion": ["gini", "entropy"],
    },
}
GRID_MODELS = tuple(GRIDS)


def average_precision_scorer(estimator, X, y) -> float:
    """The TPE objective's score for one fold: AP of P(y = 1)."""
    return float(average_precision_score(np.asarray(y).astype(int), _positive_proba(estimator, X)))


def grid_search(
    name: str,
    X,
    y,
    *,
    cv,
    numeric: list[str],
    categorical: list[str],
    seed: int,
    grid: dict[str, list] | None = None,
    n_jobs: int | None = None,
) -> dict[str, Any]:
    """Exhaustive search over `grid` (default GRIDS[name]); the winner refitted on all of X.

    Returns the best configuration, its fold scores, the full table (one row
    per configuration, ranked) and the refitted estimator.
    """
    if name not in GRIDS and grid is None:
        raise ValueError(f"No grid for {name!r}. Choose from {GRID_MODELS} or pass grid=.")
    grid = dict(grid if grid is not None else GRIDS[name])
    unknown = set(grid) - set(default_search_space(name))
    if unknown:
        raise ValueError(f"{name}: {sorted(unknown)} are not in its TPE search space.")

    y = np.asarray(y).astype(int)
    folds = _check_folds(cv, len(X))
    search = GridSearchCV(
        build_model(name, numeric, categorical, seed=seed),
        param_grid={f"classifier__{k}": list(v) for k, v in grid.items()},
        scoring=average_precision_scorer,
        cv=folds,
        refit=True,
        n_jobs=n_jobs,
        error_score="raise",
    )
    start = time.perf_counter()
    search.fit(X, y)
    seconds = time.perf_counter() - start

    cv = search.cv_results_
    n_folds = len(folds)
    table = pd.DataFrame({
        **{k: [p[f"classifier__{k}"] for p in cv["params"]] for k in grid},
        "cv_mean": cv["mean_test_score"],
        "cv_std": cv["std_test_score"],
        **{f"fold_{k}": cv[f"split{k}_test_score"] for k in range(n_folds)},
    }).sort_values("cv_mean", ascending=False, ignore_index=True)

    best = search.best_index_
    return {
        "best_params": {k: search.best_params_[f"classifier__{k}"] for k in grid},
        "cv_mean": float(cv["mean_test_score"][best]),
        "cv_folds": [float(cv[f"split{k}_test_score"][best]) for k in range(n_folds)],
        "n_configs": len(cv["params"]),
        "n_folds": n_folds,
        "grid": grid,
        "table": table,
        "seconds": round(seconds, 1),
        "estimator": search.best_estimator_,
    }
