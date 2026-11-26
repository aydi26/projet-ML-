"""Ensemble of AutoML v0.3 - Owner: Module 3."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score

from src.models.ensemble import (
    Average,
    Stacking,
    build_combiner,
    diversity_report,
    forward_scores,
    out_of_fold_predictions,
)

FOLDS = [(np.arange(0, 100), np.arange(100, 150)), (np.arange(0, 150), np.arange(150, 200))]


def test_out_of_fold_covers_each_window_once():
    X = np.arange(200.0).reshape(-1, 1)
    y = (np.arange(200) % 3 == 0).astype(int)
    rows, window, p = out_of_fold_predictions(DummyClassifier(strategy="prior"), X, y, FOLDS)
    assert rows.tolist() == list(range(100, 200))
    assert window.tolist() == [0] * 50 + [1] * 50
    # A prior model predicts its own training prevalence: proof each window was
    # fitted on its own earlier rows, not on the window.
    assert p[0] == pytest.approx(y[:100].mean())
    assert p[-1] == pytest.approx(y[:150].mean())


def test_out_of_fold_refuses_overlapping_windows():
    X, y = np.zeros((200, 1)), np.r_[np.zeros(100), np.ones(100)].astype(int)
    overlapping = [(np.arange(0, 100), np.arange(100, 160)), (np.arange(0, 150), np.arange(150, 200))]
    with pytest.raises(ValueError, match="overlap"):
        out_of_fold_predictions(DummyClassifier(), X, y, overlapping)


def test_average_is_the_mean_and_learns_nothing():
    P = np.array([[0.1, 0.3], [0.5, 0.7]])
    avg = Average().fit(P, np.array([0, 1]))
    assert avg.predict_proba(P).tolist() == pytest.approx([0.2, 0.6])
    assert avg.params()["weights"] == [0.5, 0.5]


def test_stacking_weights_the_informative_member():
    rng = np.random.default_rng(0)
    y = (rng.random(5_000) < 0.2).astype(int)
    good = np.clip(0.2 + 0.4 * (y - 0.2) + rng.normal(0, 0.1, y.size), 0.01, 0.99)
    noise = rng.uniform(0.01, 0.99, y.size)
    w = Stacking().fit(np.column_stack([good, noise]), y).params()["weights"]
    assert w[0] > 5 * abs(w[1])


def test_forward_scores_never_fit_on_the_scored_window():
    """Stacking skips the first window; each later window uses earlier ones only."""
    rng = np.random.default_rng(1)
    window = np.repeat([0, 1, 2], 300)
    y = (rng.random(900) < 0.3).astype(int)
    P = np.column_stack([np.clip(y * 0.3 + rng.random(900) * 0.7, 0, 1), rng.random(900)])
    assert len(forward_scores("average", P, y, window, average_precision_score)) == 3
    stacked = forward_scores("stacking", P, y, window, average_precision_score)
    assert len(stacked) == 2
    manual = Stacking().fit(P[window < 2], y[window < 2]).predict_proba(P[window == 2])
    assert stacked[1] == pytest.approx(average_precision_score(y[window == 2], manual))


def test_unknown_combination_fails():
    with pytest.raises(ValueError):
        build_combiner("voting")


def test_diversity_report():
    rng = np.random.default_rng(2)
    a = rng.random(500)
    y = (rng.random(500) < 0.5).astype(int)
    preds = {"a": a, "same": a * 2, "other": rng.random(500)}
    ranks = diversity_report(preds)
    assert ranks.loc["a", "same"] == pytest.approx(1.0)
    assert abs(ranks.loc["a", "other"]) < 0.2
    errors = diversity_report(preds, y)
    assert isinstance(errors, pd.DataFrame) and errors.shape == (3, 3)


def test_v0_3_end_to_end(tmp_path, monkeypatch):
    """v0.3 reads its members' recorded runs, fits only the combiners, records n_trials = 0."""
    from src import config
    from src.automl import v0_3
    from src.automl.experiment import record_version
    from src.automl.pipeline import run_automl
    from src.utils.io import load_results
    from tests.test_classical import CAT, NUM

    monkeypatch.setattr(config, "CONFIGS", tmp_path / "configs")
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    rng = np.random.default_rng(1)
    n = 1_500
    fico = rng.integers(660, 800, n).astype(float)
    df = pd.DataFrame({
        "annual_inc": rng.lognormal(11, 0.5, n), "fico_range_low": fico,
        "fico_range_high": fico + 4, "fico_mean": fico + 2,
        "home_ownership": rng.choice(["RENT", "OWN", "MORTGAGE"], n),
        "purpose": rng.choice(["debt", "card", "car"], n),
    })
    y = ((-(fico - 730) / 30 + rng.normal(size=n)) > 1.0).astype(int)
    Xtr, ytr, Xva, yva = df.iloc[:1_200], y[:1_200], df.iloc[1_200:], y[1_200:]
    folds = [(np.arange(0, 600), np.arange(600, 900)), (np.arange(0, 900), np.arange(900, 1_200))]
    for version, models in (("v0_1", ["logreg"]), ("v0_2", ["random_forest", "lightgbm"])):
        res = run_automl(Xtr, ytr, Xva, yva, models=models, cv=folds, n_trials=2,
                         metric="pr_auc", seed=0, columns=(NUM, CAT), n_boot=20)
        for r in res.values():
            r["compare"] = {}
        record_version(res, version=version, feature_set="approved", columns=(NUM, CAT), seed=0,
                       n_trials=2, date="20261126", comparisons={k: {} for k in res})

    out = v0_3.run(Xtr, ytr, Xva, yva, cv=folds, n_trials=30, seed=0, columns=(NUM, CAT),
                   feature_set="approved", references={}, date="20261127")
    assert set(out) == {"average", "stacking"}
    assert len(out["average"]["cv_folds"]) == 2 and len(out["stacking"]["cv_folds"]) == 1
    saved = load_results("v0_3__stacking-approved__seed0__20261127")
    assert saved["n_trials"] == 0
    assert "v0_2" in saved["compare"]
    assert set(saved["extra"]["diversity"]["oof_member_ap"]) == {"logreg", "random_forest", "lightgbm"}
