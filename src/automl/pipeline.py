"""Shared AutoML machinery. Owner: Module 3.

Every version runs through this, so the equal-budget rule of
docs/07_EVALUATION_PROTOCOL.md section 2.1 holds by construction rather than by
discipline.
"""

from __future__ import annotations


def run_automl(
    X_train,
    y_train,
    X_valid,
    y_valid,
    *,
    models: list[str],
    cv,
    n_trials: int,
    metric: str,
    seed: int,
):
    """Search over models and hyperparameters; return the ranked results.

    `cv` must be the splitter from validation.splits. Passing a plain KFold on
    time-ordered data is leakage.

    `n_trials` is the shared budget. The same value is used for every version,
    so the comparison in Milestone 4 is fair.
    """
    raise NotImplementedError("TODO(M3)")


def search_hyperparameters(model_name: str, X, y, *, cv, n_trials: int, metric: str, seed: int):
    """Hyperparameter search for one algorithm. Returns best params and score."""
    raise NotImplementedError("TODO(M3)")


def leaderboard(results: dict):
    """Rank model results on the primary metric, with uncertainty.

    A leaderboard of bare point estimates invites declaring a winner on the
    third decimal. Carry the intervals through.
    """
    raise NotImplementedError("TODO(M3)")
