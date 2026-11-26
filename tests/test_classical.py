"""Model builders of AutoML v0.1 — Owner: Module 3."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from src.automl.pipeline import run_automl
from src.models.classical import (
    V0_1_MODELS,
    DropCorrelatedColumns,
    build_model,
    default_search_space,
)


@pytest.fixture
def frame():
    """Shaped like the approved feature set: FICO bounds and their mean are copies."""
    rng = np.random.default_rng(1)
    n = 1_500
    fico_low = rng.integers(660, 800, n).astype(float)
    df = pd.DataFrame({
        "annual_inc": rng.lognormal(11, 0.5, n),
        "fico_range_low": fico_low,
        "fico_range_high": fico_low + 4,
        "fico_mean": fico_low + 2,
        "home_ownership": rng.choice(["RENT", "OWN", "MORTGAGE"], n),
        "purpose": rng.choice(["debt", "card", "car"], n),
    })
    df.loc[rng.random(n) < 0.05, "annual_inc"] = np.nan
    risk = -(fico_low - 730) / 30 + rng.normal(size=n)
    y = (risk > 1.0).astype(int)
    return df, y


NUM = ["annual_inc", "fico_range_low", "fico_range_high", "fico_mean"]
CAT = ["home_ownership", "purpose"]


def test_duplicates_and_constants_are_dropped():
    X = np.column_stack([np.arange(10.0), np.arange(10.0) * 2 + 1, np.ones(10), np.r_[np.zeros(5), np.ones(5)]])
    step = DropCorrelatedColumns().fit(X)
    assert step.keep_.tolist() == [0, 3]            # copy (col 1) and constant (col 2) dropped
    assert step.transform(X).shape == (10, 2)


def test_decorrelation_is_decided_on_training_rows_only(frame):
    """A column constant on the fitting rows is dropped even if it varies later."""
    X = np.column_stack([np.arange(20.0), np.r_[np.zeros(10), np.arange(10.0)]])
    step = DropCorrelatedColumns().fit(X[:10])
    assert step.keep_.tolist() == [0]
    assert step.transform(X).shape == (20, 1)


@pytest.mark.parametrize("name", V0_1_MODELS)
def test_every_family_fits_and_outputs_probabilities(frame, name):
    df, y = frame
    model = build_model(name, NUM, CAT).fit(df, y)
    p = model.predict_proba(df)[:, list(model.classes_).index(1)]
    assert p.shape == (len(df),)
    assert ((p >= 0) & (p <= 1)).all()
    # The three FICO columns collapse to one after the decorrelate step.
    kept = model.named_steps["decorrelate"].keep_.size
    encoded = model.named_steps["preprocessor"].transform(df.iloc[:5]).shape[1]
    assert kept <= encoded - 2


@pytest.mark.parametrize("name", V0_1_MODELS)
def test_builders_return_unfitted_pipelines(name):
    model = build_model(name, NUM, CAT)
    assert not hasattr(model.named_steps["classifier"], "classes_")
    clone(model)  # must be clonable, or the per-fold refit would break


def test_scaling_follows_the_family():
    def has_scaler(name):
        num = build_model(name, NUM, CAT).named_steps["preprocessor"].transformers[0][1]
        return "scaler" in num.named_steps

    assert has_scaler("logreg") and has_scaler("linear_svm")
    assert not has_scaler("decision_tree")


def test_unknown_names_and_params_fail_clearly():
    with pytest.raises(ValueError):
        build_model("kernel_svm", NUM, CAT)
    with pytest.raises(TypeError):
        build_model("logreg", NUM, CAT, max_depth=3)
    with pytest.raises(ValueError):
        default_search_space("kernel_svm")


@pytest.mark.parametrize("name", V0_1_MODELS)
def test_search_space_matches_the_constructor(frame, name):
    """Every searchable parameter must be accepted by the builder."""
    df, y = frame
    space = default_search_space(name)
    assert 1 <= len(space) <= 3                      # small spaces: 30 trials cover them
    params = {k: (v[1][0] if v[0] == "cat" else v[1]) for k, v in space.items()}
    build_model(name, NUM, CAT, **params).fit(df, y)


def test_run_automl_with_the_real_families(frame):
    df, y = frame
    folds = [(np.arange(0, 600), np.arange(600, 900)), (np.arange(0, 900), np.arange(900, 1_200))]
    res = run_automl(
        df.iloc[:1_200], y[:1_200], df.iloc[1_200:], y[1_200:],
        models=V0_1_MODELS, cv=folds, n_trials=2, metric="pr_auc", seed=0,
        columns=(NUM, CAT), n_boot=20,
    )
    assert set(res) == set(V0_1_MODELS)
    assert all(r["n_trials"] == 2 for r in res.values())


# --- v0.2 families ------------------------------------------------------------
from src.models.classical import V0_2_MODELS  # noqa: E402


@pytest.mark.parametrize("name", V0_2_MODELS)
def test_v0_2_families_fit_and_space_matches(frame, name):
    df, y = frame
    space = default_search_space(name)
    assert 1 <= len(space) <= 5                      # capacity knobs only
    params = {k: (v[1][0] if v[0] == "cat" else v[1]) for k, v in space.items()}
    model = build_model(name, NUM, CAT, **params).fit(df, y)
    p = model.predict_proba(df)[:, 1]
    assert ((p >= 0) & (p <= 1)).all()
    assert "scaler" not in build_model(name, NUM, CAT).named_steps["preprocessor"].transformers[0][1].named_steps


@pytest.mark.parametrize("name", V0_2_MODELS)
def test_v0_2_seed_is_deterministic_and_matters(frame, name):
    """Same seed, same probabilities; another seed, other probabilities (doc 10 L1.5).

    "Same" is to 1e-12, not bitwise: the random forest averages its trees in
    parallel threads, so the summation order, and the last bit, varies between
    calls (measured: 6e-17). The trees themselves are identical.
    """
    df, y = frame

    def fit(seed):
        return build_model(name, NUM, CAT, seed=seed).fit(df, y).predict_proba(df)[:, 1]

    assert np.allclose(fit(0), fit(0), rtol=0, atol=1e-12)
    assert np.abs(fit(0) - fit(1)).max() > 1e-6
