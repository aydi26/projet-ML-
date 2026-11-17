"""Run one AutoML version from the command line. Owner: Module 3.

    python scripts/run_automl.py --version v0_1 --trials 30 --seed 42

Why a CLI and not only notebooks: criterion 3 rewards *"clean modular
scripts/notebooks"* and reproducible metrics. A run launched from here is
recorded as a config plus a result file, so any number in the report can be
traced back to the exact code and seed that produced it.

Keep `--trials` identical across versions — an unequal search budget invalidates
the comparison (docs/07_EVALUATION_PROTOCOL.md section 2.1).
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

VERSIONS = ["v0_1", "v0_2", "v0_3", "v0_4"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", required=True, choices=VERSIONS)
    ap.add_argument("--trials", type=int, required=True, help="shared search budget")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=4)
    args = ap.parse_args()

    from src.utils.seeds import set_all_seeds

    set_all_seeds(args.seed)

    module = importlib.import_module(f"src.automl.{args.version}")

    # TODO(M3): load the processed frame, build the splits and the folds, then:
    #   results = module.run(X_tr, y_tr, X_va, y_va, cv=folds,
    #                        n_trials=args.trials, seed=args.seed)
    # and print the leaderboard.
    raise NotImplementedError(
        f"TODO(M3): wire up {args.version}. "
        "Implement src/automl/pipeline.py first, then this entry point."
    )


if __name__ == "__main__":
    sys.exit(main())
