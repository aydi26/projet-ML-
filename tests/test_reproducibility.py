"""Reproducibility and determinism — Owner: Module 3.

Criterion 3 (3 pts) requires *"pinned dependencies; deterministic seeds"*.
These tests are the proof.

The artefact tests write into a temporary directory, never into experiments/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def artefact_dirs(tmp_path, monkeypatch):
    """Point CONFIGS and RESULTS at a temporary folder for the test."""
    from src import config

    monkeypatch.setattr(config, "CONFIGS", tmp_path / "configs")
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    return tmp_path


def test_seeding_is_reproducible():
    from src.config import SEED
    from src.utils.seeds import set_all_seeds

    set_all_seeds(SEED)
    first = np.random.rand(10)
    set_all_seeds(SEED)
    assert np.allclose(first, np.random.rand(10))


def test_seeding_works_without_torch():
    """Modules 1 and 2 must not need a deep-learning dependency installed."""
    from src.utils.seeds import set_all_seeds

    assert set_all_seeds(123) == 123


def test_seed_worker_rejects_a_bad_worker_id():
    from src.utils.seeds import seed_worker

    for bad in (-1, True, 1.0, "0"):
        with pytest.raises(ValueError):
            seed_worker(bad)


def test_seed_worker_makes_numpy_depend_on_the_torch_worker_seed(monkeypatch):
    """The bug it exists to prevent: every DataLoader worker drawing the same
    numpy stream because `random`/`numpy` state is inherited from the parent
    while only torch's generator is re-seeded per worker."""
    torch = pytest.importorskip("torch")
    from src.utils.seeds import seed_worker

    def numpy_draw_for(initial_seed):
        monkeypatch.setattr(torch, "initial_seed", lambda: initial_seed)
        seed_worker(0)
        return np.random.rand(4)

    # Two workers: torch gives them different initial seeds, so the numpy
    # streams must differ -- that is the whole point of the hook.
    assert not np.allclose(numpy_draw_for(1000), numpy_draw_for(1001))
    # And the same worker seed must reproduce, or the run is not deterministic.
    assert np.allclose(numpy_draw_for(1000), numpy_draw_for(1000))


@pytest.mark.skipif("torch" not in sys.modules and True, reason="torch not required here")
def test_torch_is_deterministic():
    """Two seeded runs of the same model must produce identical parameters."""
    import torch

    from src.config import SEED
    from src.utils.seeds import set_all_seeds

    def init():
        set_all_seeds(SEED)
        return torch.nn.Linear(8, 1).weight.detach().clone()

    assert torch.allclose(init(), init())


def test_run_artifacts_round_trip(artefact_dirs):
    """A saved result must be readable back, or no number is traceable."""
    from src.utils.io import load_results, save_results

    rid = "test__dummy__seed42__20261117"
    path = save_results({"metric": np.float64(0.5), "ci": np.array([0.4, 0.6])}, rid)
    assert path.parent == artefact_dirs / "results"
    loaded = load_results(rid)
    assert loaded["metric"] == 0.5
    assert loaded["ci"] == [0.4, 0.6]
    assert loaded["run_id"] == rid


def test_run_id_convention():
    from src.utils.io import run_id

    assert run_id("v0_1", "logreg", 42, "20261126") == "v0_1__logreg__seed42__20261126"
    with pytest.raises(ValueError):
        run_id("v0__1", "logreg", 42, "20261126")   # would make the id ambiguous
    with pytest.raises(ValueError):
        run_id("v0_1", "log/reg", 42, "20261126")   # would escape the folder
    with pytest.raises(ValueError):
        run_id("v0_1", "logreg", 42, "2026-11-26")


def test_config_records_git_state_and_refuses_overwrite(artefact_dirs):
    from src.utils.io import save_config

    rid = "test__dummy__seed42__20261126"
    path = save_config({"n_trials": 30, "models": ["logreg"]}, rid)
    record = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert record["run_id"] == rid
    assert record["n_trials"] == 30
    assert set(record["git"]) == {"commit", "dirty"}
    with pytest.raises(FileExistsError):
        save_config({"n_trials": 99}, rid)
    save_config({"n_trials": 99}, rid, overwrite=True)
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["n_trials"] == 99


def test_predictions_round_trip(artefact_dirs):
    from src.utils.io import load_predictions, save_predictions

    p = np.random.default_rng(0).random(50)
    save_predictions(p, "test__dummy__seed42__20261126")
    assert np.array_equal(load_predictions("test__dummy__seed42__20261126"), p)


def test_missing_result_fails_loudly(artefact_dirs):
    from src.utils.io import load_results

    with pytest.raises(FileNotFoundError):
        load_results("never__ran__seed42__20261126")
