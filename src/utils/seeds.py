"""Determinism. Owner: Module 3.

Criterion 3 requires "deterministic seeds". Seeding `random` and `numpy` alone
is not enough once a neural network is involved: cuDNN selects algorithms by
benchmarking, and each DataLoader worker gets its own RNG stream.

Call `set_all_seeds()` at the top of every notebook, before building anything.
"""

from __future__ import annotations

from ..config import SEED


def set_all_seeds(seed: int = SEED, *, deterministic_torch: bool = True) -> int:
    """Seed every RNG the project can touch; return the seed for logging.

    Must cover, at minimum:
      - PYTHONHASHSEED, `random`, `numpy`
      - torch CPU and CUDA generators, if torch is installed
      - cuDNN determinism flags when `deterministic_torch` is True

    Importing torch must stay optional: modules 1 and 2 should not need it.
    """
    raise NotImplementedError("TODO(M3)")


def seed_worker(worker_id: int) -> None:
    """`worker_init_fn` for a torch DataLoader, so workers are reproducible."""
    raise NotImplementedError("TODO(M4)")
