"""Reproducibility and determinism — Owner: Module 3.

Criterion 3 (3 pts) requires *"pinned dependencies; deterministic seeds"*.
These tests are the proof.

Remove `@pytest.mark.skip` as you implement `src/utils/`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skip(reason="TODO(M3): implement src/utils/seeds.py and io.py")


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


def test_run_artifacts_round_trip(tmp_path):
    """A saved result must be readable back, or no number is traceable."""
    from src.utils.io import load_results, save_results

    rid = "test__dummy__seed42__20261117"
    save_results({"metric": 0.5}, rid)
    assert load_results(rid)["metric"] == 0.5
