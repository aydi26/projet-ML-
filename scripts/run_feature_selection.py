"""Filter, wrapper and embedded feature selection on the extended set. Owner: Module 3.

    python scripts/run_feature_selection.py

What it answers: inside the same pipeline, folds and score as every AutoML
version, does a data-driven selection step (ANOVA filter, RFE wrapper, L1
embedded) improve the v0.1 logistic regression on the extended set over
keeping every column? Design and reasons: src/automl/feature_selection.py.

Why the extended set only: the approved set has six inputs (21 encoded columns
after decorrelation), already chosen by Module 1's point-in-time review; the
extended set is the one with candidate fields to prune.

What it does not do: it changes no version and no winner, and reads no test
row. The best configuration on the folds is scored ONCE on validation, paired
with the recorded v0.1 logistic regression (the no-selection reference). That
look is descriptive and recorded in doc 07's change log.

Outputs:
    experiments/configs/featsel__logreg-extended__seed<seed>__<date>.yaml   committed
    experiments/results/featsel__logreg-extended__seed<seed>__<date>.json|.npy
    experiments/results/featsel__summary__<date>.csv

Expected cost: about 10-15 minutes, most of it in the L1 fits (liblinear L1
took 30-49 s per fit in the v0.1 timing screen).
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42, help="the v0.1 run whose C is reused")
    ap.add_argument("--tpe-date", default="20261126", help="date field of the recorded v0.1 runs")
    ap.add_argument("--date", default=dt.date.today().strftime("%Y%m%d"))
    ap.add_argument("--overwrite", action="store_true", help="replace the config of the same run id")
    args = ap.parse_args()

    import numpy as np

    from src.automl.experiment import feature_columns, load_experiment_data
    from src.automl.feature_selection import compare_selection, selected_columns
    from src.automl.pipeline import _positive_proba
    from src.config import RESULTS
    from src.evaluation.metrics import bootstrap_ci, compare, evaluate
    from src.features.preprocessing import make_xy
    from src.utils import io
    from src.utils.seeds import set_all_seeds

    set_all_seeds(args.seed)
    data = load_experiment_data()
    print(f"train {len(data['train']):,} rows, valid {len(data['valid']):,} rows, "
          f"{len(data['folds'])} rolling-origin folds. No test row is returned or scored.")

    feature_set = "extended"
    numeric, categorical = feature_columns(feature_set, data["train"])
    X_tr, y_tr = make_xy(data["train"], numeric, categorical)
    X_va, y_va = make_xy(data["valid"], numeric, categorical)
    y_va = np.asarray(y_va).astype(int)

    ref_id = io.run_id("v0_1", f"logreg-{feature_set}", args.seed, args.tpe_date)
    ref = io.load_results(ref_id)
    C = float(ref["best_params"]["C"])
    print(f"classifier: v0.1 logistic regression, C = {C:.5f} (from {ref_id})")

    out = compare_selection(X_tr, y_tr, cv=data["folds"], numeric=numeric, categorical=categorical,
                            seed=args.seed, C=C)
    table = out["table"]
    pd.set_option("display.width", 200)
    print(f"\n{out['n_columns']} encoded columns reach the classifier without selection")
    if out["skipped"]:
        print("skipped (would keep every column):", ", ".join(out["skipped"]))
    print(table.drop(columns=["dropped"]).round(4).to_string(index=False))

    # The no-selection row is the v0.1 model itself: it must reproduce the recorded fold score.
    none_cv = float(table.loc[table["method"] == "none", "cv_mean"].iloc[0])
    print(f"reproduction check: no-selection cv {none_cv:.5f} vs recorded v0.1 {ref['cv_mean']:.5f} "
          f"(difference {none_cv - ref['cv_mean']:+.1e})")

    best = table.dropna(subset=["cv_mean"]).iloc[0]
    key = f"{best['method']} {best['setting']}"
    p_best = _positive_proba(out["fitted"][key], X_va)
    p_ref = io.load_predictions(ref_id)
    point, lo, hi = bootstrap_ci(y_va, p_best, "pr_auc", seed=args.seed)
    versus = compare(y_va, p_best, p_ref, metric="pr_auc", seed=args.seed)

    rid = io.run_id("featsel", f"logreg-{feature_set}", args.seed, args.date)
    io.save_config({
        "version": "featsel", "model": "logreg", "feature_set": feature_set,
        "numeric": numeric, "categorical": categorical, "seed": args.seed, "C": C,
        "configurations": table[["method", "setting"]].to_dict(orient="records"),
        "n_folds": len(data["folds"]), "metric": "pr_auc", "compared_to": ref_id,
        "best": key,
    }, rid, overwrite=args.overwrite)
    io.save_results({
        "table": table.to_dict(orient="records"), "n_columns": out["n_columns"], "skipped": out["skipped"],
        "best": key, "best_columns": selected_columns(out["fitted"][key]),
        "valid": evaluate(y_va, p_best), "valid_ci": [point, lo, hi],
        "compare": {"no_selection": versus},
        "reference": {"run_id": ref_id, "cv_mean": ref["cv_mean"], "valid_pr_auc": ref["valid"]["pr_auc"]},
    }, rid)
    io.save_predictions(p_best, rid)
    summary = RESULTS / f"featsel__summary__{args.date}.csv"
    table.to_csv(summary, index=False)

    print(f"\nbest on the folds: {key} ({int(best['n_columns'])} columns), cv {best['cv_mean']:.4f}")
    if best["method"] == "none":
        print("No selection method beats keeping every column on the folds.")
    print(f"validation AP {point:.4f} vs no selection {ref['valid']['pr_auc']:.4f}: "
          f"{versus['difference']:+.4f} [{versus['lower']:+.4f}, {versus['upper']:+.4f}]")
    for _, r in table.iterrows():
        if r["dropped"]:
            print(f"  {r['method']:<8} {r['setting']:<8} drops {len(r['dropped'])}: {', '.join(r['dropped'][:12])}"
                  + (" ..." if len(r["dropped"]) > 12 else ""))
    print(f"wrote {summary.relative_to(ROOT)}")
    print("\nNo test row was scored. No version or winner is changed by this run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
