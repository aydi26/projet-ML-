"""Grid search on the v0.1 baselines, and the sklearn equivalents of the ensembles. Owner: Module 3."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.automl.grid import GRIDS, grid_search
from src.automl.pipeline import cross_validate
from src.models.classical import _SPACES, build_model
from src.models.ensemble import Average

NUM = ["annual_inc", "fico_range_low"]
CAT = ["purpose"]
# Rolling-origin shape: growing training rows, later disjoint windows, and the
# first rows never scored, so the folds are NOT a partition.
FOLDS = [
    (np.arange(0, 600), np.arange(600, 900)),
    (np.arange(0, 900), np.arange(900, 1200)),
    (np.arange(0, 1200), np.arange(1200, 1500)),
]


@pytest.fixture
def frame():
    rng = np.random.default_rng(3)
    n = 1_500
    fico = rng.integers(660, 800, n).astype(float)
    df = pd.DataFrame({
        "annual_inc": rng.lognormal(11, 0.5, n),
        "fico_range_low": fico,
        "purpose": rng.choice(["debt", "card", "car"], n),
    })
    y = ((-(fico - 730) / 30 + rng.normal(size=n)) > 1.0).astype(int)
    return df, y


@pytest.mark.parametrize("name", sorted(GRIDS))
def test_grid_stays_inside_the_tpe_space(name):
    """The grid searches the region TPE searched, no wider and no other knobs."""
    space = _SPACES[name]
    assert set(GRIDS[name]) == set(space)
    for knob, values in GRIDS[name].items():
        spec = space[knob]
        if spec[0] == "cat":
            assert set(values) == set(spec[1])
        else:
            assert spec[1] <= min(values) and max(values) <= spec[2]


def test_grid_score_is_the_tpe_objective(frame):
    """A grid point's mean equals cross_validate, the function TPE optimises."""
    df, y = frame
    out = grid_search("logreg", df, y, cv=FOLDS, numeric=NUM, categorical=CAT, seed=42,
                      grid={"C": [0.01, 1.0]})
    row = out["table"].set_index("C").loc[1.0]
    expected = cross_validate(build_model("logreg", NUM, CAT, seed=42, C=1.0), df, y, FOLDS, metric="pr_auc")
    assert row["cv_mean"] == pytest.approx(np.mean(expected), abs=1e-12)
    assert [row[f"fold_{k}"] for k in range(3)] == pytest.approx(expected, abs=1e-12)


def test_grid_refits_the_winner_on_all_rows(frame):
    df, y = frame
    out = grid_search("decision_tree", df, y, cv=FOLDS, numeric=NUM, categorical=CAT, seed=42,
                      grid={"max_depth": [2, 4], "min_samples_leaf": [20], "criterion": ["gini"]})
    assert out["n_configs"] == 2
    assert out["table"]["cv_mean"].is_monotonic_decreasing
    assert out["cv_mean"] == out["table"]["cv_mean"].iloc[0]
    clf = out["estimator"].named_steps["classifier"]
    assert clf.max_depth == out["best_params"]["max_depth"]
    assert clf.n_features_in_ > 0 and out["estimator"].predict_proba(df).shape == (len(df), 2)


def test_grid_refuses_knobs_outside_the_space(frame):
    df, y = frame
    with pytest.raises(ValueError, match="not in its TPE search space"):
        grid_search("decision_tree", df, y, cv=FOLDS, numeric=NUM, categorical=CAT, seed=42,
                    grid={"min_samples_split": [2, 10]})


def test_grid_refuses_a_shuffling_splitter(frame):
    from sklearn.model_selection import KFold

    df, y = frame
    with pytest.raises(TypeError, match="splitter"):
        grid_search("logreg", df, y, cv=KFold(3), numeric=NUM, categorical=CAT, seed=42)


def test_v0_3_average_is_sklearn_soft_voting():
    """v0.3 `average` = VotingClassifier(voting="soft") with equal weights, on the same members."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] + 0.5 * rng.normal(size=400) > 0).astype(int)
    members = [("lr", LogisticRegression()), ("tree", DecisionTreeClassifier(max_depth=3, random_state=0))]
    vote = VotingClassifier(members, voting="soft").fit(X, y)
    P = np.column_stack([est.fit(X, y).predict_proba(X)[:, 1] for _, est in members])
    assert Average().fit(P, y).predict_proba(P) == pytest.approx(vote.predict_proba(X)[:, 1], abs=1e-12)
