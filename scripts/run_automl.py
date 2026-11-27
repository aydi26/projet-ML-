"""Run one AutoML version from the command line. Owner: Module 3.

    python scripts/run_automl.py --version v0_1 --trials 30
    python scripts/run_automl.py --version v0_1 --trials 30 --seeds 42 --feature-sets approved

Why a CLI and not only notebooks: criterion 3 rewards *"clean modular
scripts/notebooks"* and reproducible metrics. A run launched from here is
recorded as a config plus a result file, so any number in the report can be
traced back to the exact code and seed that produced it.

Keep `--trials` identical across versions - an unequal search budget invalidates
the comparison (docs/07_EVALUATION_PROTOCOL.md section 2.1).

Outputs, per version x feature set x seed x model:
    experiments/configs/<run_id>.yaml        committed
    experiments/results/<run_id>.json|.npy   gitignored
and one summary over seeds per feature set:
    experiments/results/<version>__summary-<feature_set>__<date>.csv
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VERSIONS = ["v0_1", "v0_2", "v0_3", "v0_4"]


def main() -> int:
    from src.automl.experiment import FEATURE_SETS, SEEDS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True, choices=VERSIONS)
    ap.add_argument("--trials", type=int, required=True, help="shared search budget")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--feature-sets", nargs="+", default=list(FEATURE_SETS), choices=FEATURE_SETS)
    ap.add_argument("--date", default=dt.date.today().strftime("%Y%m%d"),
                    help="date field of the run ids (YYYYMMDD); defaults to today")
    ap.add_argument("--overwrite", action="store_true", help="replace configs of the same run ids")
    args = ap.parse_args()

    from src.automl.experiment import (
        feature_columns,
        load_experiment_data,
        reference_scores,
        summarise_seeds,
    )
    from src.automl.pipeline import leaderboard
    from src.config import RESULTS
    from src.features.preprocessing import make_xy
    from src.utils.seeds import set_all_seeds

    module = importlib.import_module(f"src.automl.{args.version}")
    print(f"{args.version}: models {module.MODELS}, {args.trials} trials, seeds {args.seeds}")

    data = load_experiment_data()
    references = reference_scores(data)
    print(f"train {len(data['train']):,} rows, valid {len(data['valid']):,} rows, "
          f"{len(data['folds'])} rolling-origin folds. No test row is returned or scored.")

    pd.set_option("display.width", 200)
    for feature_set in args.feature_sets:
        columns = feature_columns(feature_set, data["train"])
        X_tr, y_tr = make_xy(data["train"], *columns)
        X_va, y_va = make_xy(data["valid"], *columns)
        print(f"\n=== feature set: {feature_set} ({len(columns[0])} numeric, {len(columns[1])} categorical)")

        # v0.4 carves its early-stopping holdout by origination date, and
        # `make_xy` returns feature columns only, so it is the one version that
        # needs the dates passed alongside. Kept conditional rather than added
        # to every signature, so v0.1-v0.3 are untouched.
        extra = {"train_time": data["train"]["issue_d"]} if args.version == "v0_4" else {}

        per_seed = {}
        for seed in args.seeds:
            set_all_seeds(seed)
            per_seed[seed] = module.run(
                X_tr, y_tr, X_va, y_va, cv=data["folds"], n_trials=args.trials,
                seed=seed, columns=columns, feature_set=feature_set,
                references=references, date=args.date, overwrite=args.overwrite,
                **extra,
            )
            print(f"\n--- seed {seed}")
            print(leaderboard(per_seed[seed]).round(4).to_string(index=False))
            for model, r in per_seed[seed].items():
                line = "  ".join(
                    f"vs {ref} {c['difference']:+.4f} [{c['lower']:+.4f}, {c['upper']:+.4f}]"
                    for ref, c in r["compare"].items()
                )
                print(f"  {model:<14} {line}")

        summary = summarise_seeds(per_seed)
        out = RESULTS / f"{args.version}__summary-{feature_set}__{args.date}.csv"
        summary.to_csv(out, index=False)
        print(f"\n=== summary over seeds {args.seeds}, feature set {feature_set}")
        print(summary.round(4).to_string(index=False))
        print(f"wrote {out.relative_to(ROOT)}")

    print("\nNo test row was scored here; the test block is scored once, by scripts/run_final_test.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
