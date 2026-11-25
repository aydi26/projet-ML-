from __future__ import annotations

import numpy as np
import pytest


def test_baseline_pipeline_fits_and_returns_probabilities(toy_timeseries):
    from src.models.baseline import build_baseline

    numeric = ["amount", "income", "score", "sparse"]
    categorical = ["category"]
    X = toy_timeseries[numeric + categorical]
    y = toy_timeseries["target"]

    model = build_baseline(numeric, categorical, y_train=y)
    model.fit(X.iloc[:2000], y.iloc[:2000])
    probabilities = model.predict_proba(X.iloc[2000:])

    assert probabilities.shape == (len(X) - 2000, 2)
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_baseline_rejects_blacklisted_features():
    from src.validation.leakage import LeakageError
    from src.models.baseline import build_baseline

    with pytest.raises(LeakageError, match="recovery_amount"):
        build_baseline(["recovery_amount"], [])


def test_trivial_baselines_fit_on_train_and_predict(toy_timeseries):
    from src.models.baseline import build_trivial_baselines

    numeric = ["amount"]
    X = toy_timeseries[numeric]
    y = toy_timeseries["target"]
    models = build_trivial_baselines(X.iloc[:2000], y.iloc[:2000])

    assert set(models) == {"majority_class", "stratified_random"}
    for model in models.values():
        assert model.predict_proba(X.iloc[2000:]).shape == (
            len(X) - 2000,
            2,
        )


def test_calibrator_is_fitted_from_validation_probabilities(toy_timeseries):
    from src.models.baseline import build_baseline, calibrate

    numeric = ["amount", "income", "score"]
    categorical = ["category"]
    X = toy_timeseries[numeric + categorical]
    y = toy_timeseries["target"]

    model = build_baseline(numeric, categorical)
    model.fit(X.iloc[:2000], y.iloc[:2000])
    calibrator = calibrate(
        model, X.iloc[2000:], y.iloc[2000:], method="sigmoid"
    )
    probabilities = model.predict_proba(X.iloc[2000:])[:, 1]
    calibrated = calibrator(probabilities)

    assert calibrated.shape == probabilities.shape
    assert np.all((calibrated >= 0) & (calibrated <= 1))
