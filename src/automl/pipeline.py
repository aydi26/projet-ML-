"""Shared AutoML machinery. Owner: Module 3.

Every version runs through this, so the equal-budget rule of
docs/07_EVALUATION_PROTOCOL.md section 2.1 holds by construction rather than by
discipline: one function, one `n_trials`, one set of folds, one metric.

How a model is searched and scored:

    1. Hyperparameters  -> Optuna TPE, `n_trials` trials, each trial scored as the
                           mean metric over the rolling-origin folds of the
                           TRAINING block (docs/04 section 2.3).
    2. Refit            -> the best trial's model is refitted on the whole
                           training block.
    3. Validation       -> scored once per model on 2015-H1, with a bootstrap
                           interval. Validation never steers the search.
    4. Test             -> never here. It is scored once, in week 4.

Search-space format, shared with src/models/classical.py:

    {"C": ("float", 1e-4, 1e2, "log"),     # log-uniform float
     "max_depth": ("int", 2, 12),          # integer, inclusive bounds
     "penalty": ("cat", ["l1", "l2"])}     # categorical
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone

from src.evaluation.metrics import LOWER_IS_BETTER, _metric_fn, bootstrap_ci, evaluate

Folds = Sequence[tuple[np.ndarray, np.ndarray]]

# Optuna logs one line per trial at INFO; keep the console for our own summary.
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------------------------------------------------------------------------
# Guards
# ---------------------------------------------------------------------------
def _check_folds(cv, n_rows: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Accept only explicit index folds, such as `rolling_origin_folds` returns.

    A splitter object (KFold, StratifiedKFold, ...) is refused outright: on
    time-ordered data it shuffles future vintages into training, which is the
    leakage docs/04 section 5 vector 2 forbids. Forcing the caller to pass the
    folds themselves makes that mistake impossible rather than discouraged.
    """
    if hasattr(cv, "split") or isinstance(cv, int):
        raise TypeError(
            "cv must be the list of (train_idx, valid_idx) folds returned by "
            "src.validation.splits.rolling_origin_folds, not a splitter or an int. "
            "A KFold on time-ordered loans trains on the future."
        )
    folds = [(np.asarray(tr), np.asarray(va)) for tr, va in cv]
    if not folds:
        raise ValueError("cv contains no folds.")
    for k, (tr, va) in enumerate(folds, start=1):
        if tr.size == 0 or va.size == 0:
            raise ValueError(f"fold {k} is empty.")
        if min(tr.min(), va.min()) < 0 or max(tr.max(), va.max()) >= n_rows:
            raise IndexError(f"fold {k} indexes rows outside the training frame.")
        if np.intersect1d(tr, va).size:
            raise ValueError(f"fold {k} uses the same rows to fit and to score.")
    return folds


def _positive_proba(estimator, X) -> np.ndarray:
    """P(y = 1). Every model must expose predict_proba: the metric ranks probabilities."""
    if not hasattr(estimator, "predict_proba"):
        raise TypeError(
            f"{type(estimator).__name__} has no predict_proba. Wrap it in "
            "CalibratedClassifierCV (as classical.py does for LinearSVC)."
        )
    classes = list(estimator.classes_)
    if 1 not in classes:
        raise ValueError("The fitted model has no positive class labelled 1.")
    return np.asarray(estimator.predict_proba(X))[:, classes.index(1)]


def _suggest(trial: optuna.Trial, name: str, spec: tuple) -> Any:
    """Translate one search-space entry into an Optuna suggestion."""
    kind = spec[0]
    if kind == "float":
        _, low, high, *scale = spec
        return trial.suggest_float(name, low, high, log=scale == ["log"])
    if kind == "int":
        _, low, high, *scale = spec
        return trial.suggest_int(name, low, high, log=scale == ["log"])
    if kind == "cat":
        return trial.suggest_categorical(name, list(spec[1]))
    raise ValueError(f"Unknown search-space kind {kind!r} for {name!r}.")


def _rows(X, idx):
    return X.iloc[idx] if hasattr(X, "iloc") else X[idx]


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
def cross_validate(estimator, X, y, folds: Folds, *, metric: str) -> list[float]:
    """Score an unfitted estimator on each fold; refitted from scratch per fold.

    `clone` gives every fold a fresh, unfitted copy, so the imputer, scaler and
    encoder inside the Pipeline are re-estimated on that fold's training rows
    only (docs/04 section 5 vector 3).
    """
    fn = _metric_fn(metric)
    y = np.asarray(y).astype(int)
    scores = []
    for tr, va in folds:
        model = clone(estimator).fit(_rows(X, tr), y[tr])
        scores.append(float(fn(y[va], _positive_proba(model, _rows(X, va)))))
    return scores


def search_hyperparameters(
    model_name: str,
    X,
    y,
    *,
    cv,
    n_trials: int,
    metric: str,
    seed: int,
    build: Callable[..., Any],
    space: dict[str, tuple] | None = None,
) -> dict[str, Any]:
    """Hyperparameter search for one algorithm. Returns best params and score.

    `build(**params)` must return an UNFITTED estimator, with the feature
    columns already fixed (see classical.model_builder). `space` is the search
    space and defaults to classical.default_search_space(model_name). Both are
    injectable so the search itself can be tested without the real models.

    The search is deterministic for a given seed: TPE is seeded and trials run
    one at a time (n_jobs=1), because parallel trials finish in a
    machine-dependent order and would change which points TPE proposes next.
    No pruner is used: pruning stops weak trials early, so different models
    would effectively receive different amounts of computation.
    """
    if not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError("n_trials must be a positive integer.")
    folds = _check_folds(cv, len(X))
    if space is None:
        from src.models import classical

        space = classical.default_search_space(model_name)

    def objective(trial: optuna.Trial) -> float:
        params = {name: _suggest(trial, name, spec) for name, spec in space.items()}
        scores = cross_validate(build(**params), X, y, folds, metric=metric)
        trial.set_user_attr("fold_scores", scores)
        return float(np.mean(scores))

    direction = "minimize" if metric in LOWER_IS_BETTER else "maximize"
    study = optuna.create_study(
        direction=direction, sampler=optuna.samplers.TPESampler(seed=seed)
    )
    # A model with no hyperparameter to tune is evaluated once, not n_trials
    # times on the same configuration: repeating it would only waste compute.
    study.optimize(objective, n_trials=n_trials if space else 1, n_jobs=1)

    best = study.best_trial
    return {
        "model": model_name,
        "best_params": dict(best.params),
        "cv_mean": float(best.value),
        "cv_std": float(np.std(best.user_attrs["fold_scores"])),
        "cv_folds": best.user_attrs["fold_scores"],
        "n_trials": len(study.trials),
        "n_folds": len(folds),
        "trials": [
            {"number": t.number, "params": dict(t.params), "value": t.value}
            for t in study.trials
        ],
        "build": build,
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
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
    builders: dict[str, Callable[..., Any]] | None = None,
    spaces: dict[str, dict[str, tuple]] | None = None,
    columns: tuple[list[str], list[str]] | None = None,
    n_boot: int = 1000,
) -> dict[str, dict[str, Any]]:
    """Search over models and hyperparameters; return the results per model.

    `cv` must be the folds from validation.splits.rolling_origin_folds, as
    positions into X_train. Each model is built by `builders[name]`, or, for
    the families of src/models/classical.py, from `columns` =
    (numeric, categorical). `n_trials` is the shared budget: the same value for
    every model here and for every later version, so the comparison in
    Milestone 4 is fair.

    Each entry holds the search summary, the model refitted on the full
    training block, its validation probabilities (kept for the paired
    `compare` against the baseline and the lender's references) and its
    validation metrics with a bootstrap interval on the primary metric.
    """
    if not models:
        raise ValueError("models is empty.")
    if len(set(models)) != len(models):
        raise ValueError("models contains duplicates.")
    builders, spaces = builders or {}, spaces or {}
    y_train = np.asarray(y_train).astype(int)
    y_valid = np.asarray(y_valid).astype(int)

    results: dict[str, dict[str, Any]] = {}
    for name in models:
        start = time.perf_counter()
        build = builders.get(name)
        if build is None:
            if columns is None:
                raise ValueError(f"No builder for {name!r}: pass builders or columns.")
            from src.models import classical

            build = classical.model_builder(name, *columns, seed=seed)
        search = search_hyperparameters(
            name, X_train, y_train, cv=cv, n_trials=n_trials, metric=metric,
            seed=seed, build=build, space=spaces.get(name),
        )
        model = search.pop("build")(**search["best_params"]).fit(X_train, y_train)
        p_valid = _positive_proba(model, X_valid)
        point, lo, hi = bootstrap_ci(y_valid, p_valid, metric, n_boot=n_boot, seed=seed)
        p_train = _positive_proba(model, X_train)
        results[name] = {
            **search,
            "valid": evaluate(y_valid, p_valid),
            "valid_ci": [point, lo, hi],
            # Train-validation gap, the first over/underfitting signal of doc 07 s4.
            "train_metric": float(_metric_fn(metric)(y_train, p_train)),
            "seconds": round(time.perf_counter() - start, 1),
            "estimator": model,
            "p_valid": p_valid,
        }
    return results


def leaderboard(results: dict, *, metric: str = "pr_auc") -> pd.DataFrame:
    """Rank model results on the primary metric, with uncertainty.

    A leaderboard of bare point estimates invites declaring a winner on the
    third decimal. The interval is carried through, `n_folds` shows when two CV
    means are over different windows, and the rank column is only
    an ordering: whether two neighbours really differ is answered by the paired
    `compare`, not by this table.
    """
    rows = []
    for name, r in results.items():
        point, lo, hi = r["valid_ci"]
        rows.append({
            "model": name,
            f"valid_{metric}": point,
            "ci_low": lo,
            "ci_high": hi,
            "chance": r["valid"].get(f"{metric}_chance", np.nan),
            f"cv_{metric}": r["cv_mean"],
            "cv_std": r["cv_std"],
            # Shown because fold means over different windows are not comparable:
            # v0.3 stacking skips the first window and looked better on folds
            # than LightGBM while losing on validation (AI_AUDIT A-3, doc 10 L3.3).
            "n_folds": r["n_folds"],
            f"train_{metric}": r["train_metric"],
            "n_trials": r["n_trials"],
            "seconds": r["seconds"],
        })
    board = pd.DataFrame(rows)
    ascending = metric in LOWER_IS_BETTER
    board = board.sort_values(f"valid_{metric}", ascending=ascending, ignore_index=True)
    board.insert(0, "rank", np.arange(1, len(board) + 1))
    return board
