"""Grid search on the v0.1 baselines, compared to the recorded TPE search. Owner: Module 3.

    python scripts/run_grid_search.py
    python scripts/run_grid_search.py --feature-sets approved --models logreg

What it answers: with an exhaustive GridSearchCV over the same folds, the same
pipeline and the same score, does the v0.1 logistic regression (and tree) land
on the configuration that 30 TPE trials found? Design and reasons:
src/automl/grid.py and doc 07 section 2.1.

What it does not do: it changes no version and no winner, and reads no test
row. Each grid winner is scored ONCE on validation, next to the TPE winner of
the same family, feature set and seed (paired bootstrap). That look is
descriptive: no decision depends on it, and it is recorded in doc 07's change
log.

Inputs: the recorded v0.1 runs (experiments/results/v0_1__<model>-<fs>__seed42__<tpe-date>.json|.npy).
Outputs, per model x feature set:
    experiments/configs/grid__<model>-<fs>__seed<seed>__<date>.yaml   committed
    experiments/results/grid__<model>-<fs>__seed<seed>__<date>.json|.npy
and one table over all of them:
    experiments/results/grid__summary__<date>.csv

Expected cost on the machine of the recorded runs (about 2 s per tree fit and
0.5 s per logreg fit, from the v0.1 timings): about 15 minutes in total for
2 x (13 + 50) configurations x 4 folds.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    from src.automl.experiment import FEATURE_SETS
    from src.automl.grid import GRID_MODELS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feature-sets", nargs="+", default=list(FEATURE_SETS), choices=FEATURE_SETS)
    ap.add_argument("--models", nargs="+", default=list(GRID_MODELS), choices=GRID_MODELS)
    # One seed: the grid itself has no randomness; the seed only fixes the
    # tree's tie-breaking and liblinear's order. 42 is the TPE run it is
    # compared to.
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tpe-date", default="20261126", help="date field of the recorded v0.1 runs")
    ap.add_argument("--date", default=dt.date.today().strftime("%Y%m%d"))
    ap.add_argument("--n-jobs", type=int, default=1, help="GridSearchCV workers (fits in parallel)")
    ap.add_argument("--overwrite", action="store_true", help="replace configs of the same run ids")
    args = ap.parse_args()

    import numpy as np

    from src.automl.experiment import feature_columns, load_experiment_data, reference_scores
    from src.automl.grid import grid_search
    from src.automl.pipeline import _positive_proba
    from src.config import RESULTS
    from src.evaluation.metrics import bootstrap_ci, compare, evaluate
    from src.features.preprocessing import make_xy
    from src.utils import io
    from src.utils.seeds import set_all_seeds

    data = load_experiment_data()
    baseline = reference_scores(data)["baseline"]
    print(f"train {len(data['train']):,} rows, valid {len(data['valid']):,} rows, "
          f"{len(data['folds'])} rolling-origin folds. No test row is returned or scored.")

    rows = []
    for feature_set in args.feature_sets:
        numeric, categorical = feature_columns(feature_set, data["train"])
        X_tr, y_tr = make_xy(data["train"], numeric, categorical)
        X_va, y_va = make_xy(data["valid"], numeric, categorical)
        y_va = np.asarray(y_va).astype(int)

        for model in args.models:
            set_all_seeds(args.seed)
            tpe_id = io.run_id("v0_1", f"{model}-{feature_set}", args.seed, args.tpe_date)
            tpe = io.load_results(tpe_id)
            p_tpe = io.load_predictions(tpe_id)

            g = grid_search(model, X_tr, y_tr, cv=data["folds"], numeric=numeric,
                            categorical=categorical, seed=args.seed, n_jobs=args.n_jobs)
            p_grid = _positive_proba(g["estimator"], X_va)
            point, lo, hi = bootstrap_ci(y_va, p_grid, "pr_auc", seed=args.seed)
            versus = {
                "tpe": compare(y_va, p_grid, p_tpe, metric="pr_auc", seed=args.seed),
                "baseline": compare(y_va, p_grid, baseline, metric="pr_auc", seed=args.seed),
            }
            tpe_values = [t["value"] for t in tpe["trials"] if t["value"] is not None]

            rid = io.run_id("grid", f"{model}-{feature_set}", args.seed, args.date)
            io.save_config({
                "version": "grid", "model": model, "feature_set": feature_set,
                "numeric": numeric, "categorical": categorical, "seed": args.seed,
                "grid": g["grid"], "n_configs": g["n_configs"], "n_folds": g["n_folds"],
                "metric": "pr_auc", "compared_to": tpe_id, "best_params": g["best_params"],
            }, rid, overwrite=args.overwrite)
            io.save_results({
                "best_params": g["best_params"], "cv_mean": g["cv_mean"], "cv_folds": g["cv_folds"],
                "n_configs": g["n_configs"], "n_folds": g["n_folds"], "seconds": g["seconds"],
                "table": g["table"].to_dict(orient="records"),
                "valid": evaluate(y_va, p_grid), "valid_ci": [point, lo, hi],
                "compare": versus,
                "tpe": {"run_id": tpe_id, "best_params": tpe["best_params"], "cv_mean": tpe["cv_mean"],
                        "cv_folds": tpe["cv_folds"], "valid_pr_auc": tpe["valid"]["pr_auc"],
                        "n_trials": tpe["n_trials"],
                        "trials_within_0.001": int(sum(v >= g["cv_mean"] - 0.001 for v in tpe_values))},
            }, rid)
            io.save_predictions(p_grid, rid)

            rows.append({
                "feature_set": feature_set, "model": model,
                "grid_best": g["best_params"], "tpe_best": tpe["best_params"],
                "grid_cv": g["cv_mean"], "tpe_cv": tpe["cv_mean"],
                "grid_valid": point, "tpe_valid": tpe["valid"]["pr_auc"],
                "grid_minus_tpe": versus["tpe"]["difference"],
                "ci_low": versus["tpe"]["lower"], "ci_high": versus["tpe"]["upper"],
                "grid_minus_baseline": versus["baseline"]["difference"],
                "n_configs": g["n_configs"], "seconds": g["seconds"],
            })
            r = rows[-1]
            print(f"\n{feature_set:<9} {model:<14} {g['n_configs']} configs x {g['n_folds']} folds, {g['seconds']:.0f} s")
            print(f"  grid best {r['grid_best']}  cv {r['grid_cv']:.4f}")
            print(f"  TPE  best {r['tpe_best']}  cv {r['tpe_cv']:.4f}")
            print(f"  validation AP grid {r['grid_valid']:.4f}, TPE {r['tpe_valid']:.4f}, "
                  f"grid - TPE {r['grid_minus_tpe']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]")

    summary = pd.DataFrame(rows)
    out = RESULTS / f"grid__summary__{args.date}.csv"
    summary.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    print("\n" + summary.round(4).to_string(index=False))
    print(f"wrote {out.relative_to(ROOT)}")
    print("\nNo test row was scored. No version or winner is changed by this run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
