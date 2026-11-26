"""Shared experiment helpers of the AutoML versions — Owner: Module 3."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from src.automl.experiment import (
    EXTENDED_CATEGORICAL,
    EXTENDED_NUMERIC,
    SEEDS,
    compare_to_references,
    record_version,
    summarise_seeds,
)
from src.config import ROOT


def test_extended_set_matches_the_week2_sensitivity():
    """The extended set must be the one the week-2 report measured."""
    spec = importlib.util.spec_from_file_location("run_baseline", ROOT / "scripts" / "run_baseline.py")
    run_baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_baseline)
    assert run_baseline.EXTENDED_NUMERIC == EXTENDED_NUMERIC
    assert run_baseline.EXTENDED_CATEGORICAL == EXTENDED_CATEGORICAL


def test_three_distinct_seeds():
    assert len(set(SEEDS)) == 3


def _fake_result(p, rng):
    return {
        "best_params": {"C": 1.0}, "cv_mean": 0.2, "cv_std": 0.01, "cv_folds": [0.2, 0.2],
        "n_trials": 2, "n_folds": 2, "valid": {"pr_auc": 0.3}, "valid_ci": [0.3, 0.25, 0.35],
        "train_metric": 0.31, "seconds": 1.0, "trials": [], "p_valid": p,
    }


def test_record_and_summarise(tmp_path, monkeypatch):
    from src import config
    from src.utils.io import load_predictions, load_results

    monkeypatch.setattr(config, "CONFIGS", tmp_path / "configs")
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.2).astype(int)
    good = np.clip(y * 0.5 + rng.random(400) * 0.5, 0, 1)
    refs = {"noise": rng.random(400)}

    per_seed = {}
    for seed in (1, 2, 3):
        r = _fake_result(good, rng)
        r["compare"] = compare_to_references(y, good, refs, seed=seed, n_boot=50)
        per_seed[seed] = {"m": r}
        rids = record_version(
            {"m": r}, version="v0_1", feature_set="approved", columns=(["a"], ["b"]),
            seed=seed, n_trials=2, date="20261126", comparisons={"m": r["compare"]},
        )
        assert rids == [f"v0_1__m-approved__seed{seed}__20261126"]
        assert load_results(rids[0])["compare"]["noise"]["difference"] > 0
        assert np.array_equal(load_predictions(rids[0]), good)

    summary = summarise_seeds(per_seed)
    assert summary.loc[0, "wins_noise"] == 3
    assert summary.loc[0, "n_seeds"] == 3
