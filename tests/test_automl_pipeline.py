"""AutoML search machinery — Owner: Module 3.

Runs on synthetic data with a small logistic regression, so it tests the search
itself (folds, budget, determinism, refit, scoring) independently of the real
models in src/models/classical.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.svm import LinearSVC

from src.automl.pipeline import (
    cross_validate,
    leaderboard,
    run_automl,
    search_hyperparameters,
)

SPACE = {"C": ("float", 1e-3, 1e2, "log")}


def build(**params):
    return LogisticRegression(max_iter=500, **params)


@pytest.fixture
def data():
    """1,200 rows in time order; the signal is in column a only."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(1_200, 3)), columns=["a", "b", "c"])
    y = (rng.random(1_200) < 1 / (1 + np.exp(-(X["a"] * 1.5 - 1.5)))).astype(int)
    folds = [
        (np.arange(0, 400), np.arange(400, 600)),
        (np.arange(0, 600), np.arange(600, 800)),
    ]
    return X.iloc[:800], y[:800], X.iloc[800:], y[800:], folds


def test_splitter_objects_are_refused(data):
    X, y, *_ = data
    for bad in (KFold(3), 3):
        with pytest.raises(TypeError):
            search_hyperparameters("m", X, y, cv=bad, n_trials=2, metric="pr_auc",
                                   seed=0, build=build, space=SPACE)


def test_bad_folds_are_refused(data):
    X, y, *_ = data
    overlapping = [(np.arange(0, 400), np.arange(300, 500))]
    outside = [(np.arange(0, 400), np.arange(700, 900))]
    with pytest.raises(ValueError):
        search_hyperparameters("m", X, y, cv=overlapping, n_trials=2,
                               metric="pr_auc", seed=0, build=build, space=SPACE)
    with pytest.raises(IndexError):
        search_hyperparameters("m", X, y, cv=outside, n_trials=2,
                               metric="pr_auc", seed=0, build=build, space=SPACE)


def test_budget_is_respected_and_search_is_deterministic(data):
    X, y, _, _, folds = data
    kw = dict(cv=folds, n_trials=6, metric="pr_auc", seed=7, build=build, space=SPACE)
    first = search_hyperparameters("m", X, y, **kw)
    second = search_hyperparameters("m", X, y, **kw)
    assert first["n_trials"] == 6
    assert first["n_folds"] == 2
    assert len(first["cv_folds"]) == 2
    assert first["best_params"] == second["best_params"]
    assert first["cv_mean"] == second["cv_mean"]


def test_model_without_hyperparameters_is_evaluated_once(data):
    X, y, _, _, folds = data
    out = search_hyperparameters("m", X, y, cv=folds, n_trials=30, metric="pr_auc",
                                 seed=0, build=build, space={})
    assert out["n_trials"] == 1


def test_each_fold_refits_from_scratch(data):
    """The fold score must equal a fresh fit on that fold's rows only."""
    X, y, _, _, folds = data
    scores = cross_validate(build(C=1.0), X, y, folds, metric="roc_auc")
    tr, va = folds[0]
    from sklearn.metrics import roc_auc_score

    fresh = build(C=1.0).fit(X.iloc[tr], y[tr])
    assert scores[0] == pytest.approx(roc_auc_score(y[va], fresh.predict_proba(X.iloc[va])[:, 1]))


def test_model_without_predict_proba_fails_clearly(data):
    X, y, _, _, folds = data
    with pytest.raises(TypeError, match="predict_proba"):
        cross_validate(LinearSVC(), X, y, folds, metric="pr_auc")


def test_run_automl_scores_validation_and_ranks(data):
    X_tr, y_tr, X_va, y_va, folds = data
    results = run_automl(
        X_tr, y_tr, X_va, y_va, models=["signal", "noise"], cv=folds, n_trials=3,
        metric="pr_auc", seed=0, n_boot=50,
        builders={"signal": build, "noise": lambda: build().set_params(C=1e-6)},
        spaces={"signal": SPACE, "noise": {}},
    )
    r = results["signal"]
    point, lo, hi = r["valid_ci"]
    assert lo <= point <= hi
    assert r["p_valid"].shape == (len(y_va),)
    assert r["valid"]["n"] == len(y_va)
    board = leaderboard(results)
    assert list(board["rank"]) == [1, 2]
    assert board["valid_pr_auc"].is_monotonic_decreasing


def test_lower_is_better_metric_is_minimised(data):
    X, y, _, _, folds = data
    out = search_hyperparameters("m", X, y, cv=folds, n_trials=5, metric="brier",
                                 seed=0, build=build, space=SPACE)
    values = [t["value"] for t in out["trials"]]
    assert out["cv_mean"] == min(values)


def test_leaderboard_shows_how_many_folds_each_cv_mean_covers():
    """AI_AUDIT A-3: a CV mean over 3 windows was read against one over 4.

    The v0.3 stacking skips the first window, which scores below the mean of
    the later three, so its CV mean looked
    better than LightGBM's while validation showed the opposite. The fold count
    must be visible next to every CV mean.
    """
    base = {"valid": {"pr_auc": 0.26, "pr_auc_chance": 0.15}, "cv_std": 0.01,
            "train_metric": 0.27, "n_trials": 0, "seconds": 1.0}
    results = {
        "stacking": {**base, "valid_ci": [0.2613, 0.255, 0.267], "cv_mean": 0.2278, "n_folds": 3},
        "lightgbm": {**base, "valid_ci": [0.2627, 0.257, 0.268], "cv_mean": 0.2236, "n_folds": 4},
    }
    board = leaderboard(results).set_index("model")
    assert board.loc["stacking", "n_folds"] == 3
    assert board.loc["lightgbm", "n_folds"] == 4
