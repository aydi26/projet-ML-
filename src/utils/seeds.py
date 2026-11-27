"""Determinism. Owner: Module 3.

Criterion 3 requires "deterministic seeds". Seeding `random` and `numpy` alone
is not enough once a neural network is involved: cuDNN selects algorithms by
benchmarking, and each DataLoader worker gets its own RNG stream.

Call `set_all_seeds()` at the top of every notebook, before building anything.
"""

from __future__ import annotations

import os
import random

import numpy as np

from ..config import SEED


def set_all_seeds(seed: int = SEED, *, deterministic_torch: bool = True) -> int:
    """Seed every RNG the project can touch; return the seed for logging.

    Covers PYTHONHASHSEED, `random`, `numpy`, and - only if torch is already
    installed - the torch CPU/CUDA generators and the cuDNN determinism flags.
    Importing torch stays optional so modules 1 and 2 never pay for it.

    Note on PYTHONHASHSEED: setting it here affects child processes, not the
    hash randomisation of the running interpreter. Export it before launching
    Python if string-hash order has to be reproducible too.
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:  # torch is a module-4 dependency; absence is not an error here
        import torch
    except ImportError:
        return seed

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed


def seed_worker(worker_id: int) -> None:
    """`worker_init_fn` for a torch DataLoader, so workers are reproducible.

    Pass as `DataLoader(..., worker_init_fn=seed_worker, generator=g)` with `g`
    a seeded `torch.Generator`.

    Why it is needed at all: `set_all_seeds` runs in the parent process, and a
    DataLoader with `num_workers > 0` forks *after* that. Torch gives each
    worker its own seeded torch RNG, but `random` and `numpy` in the child
    inherit the parent's state, so every worker draws the **same** stream. Any
    augmentation or sampling that reaches for `np.random` is then duplicated
    across workers — silently, and only when `num_workers > 0`, which is why
    this class of bug survives single-worker testing.

    The derivation uses `torch.initial_seed()`, which torch has already set
    per worker from the DataLoader's generator, so the streams differ between
    workers and still depend deterministically on the run seed.

    v0.4 trains with `num_workers=0` (the tensors are already in memory and the
    cost is in the model, not the loading), so nothing in this project calls
    it today. It is implemented rather than left raising because the signature
    is public, and a `worker_init_fn` that raises would surface as an opaque
    worker crash the first time someone raises `num_workers`.
    """
    if not isinstance(worker_id, int) or isinstance(worker_id, bool) or worker_id < 0:
        raise ValueError("worker_id must be a non-negative integer.")

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - torch is a module-4 dep
        raise RuntimeError(
            "seed_worker is a torch DataLoader hook; install torch to use it."
        ) from exc

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
