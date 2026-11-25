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
    """`worker_init_fn` for a torch DataLoader, so workers are reproducible."""
    raise NotImplementedError("TODO(M4)")
