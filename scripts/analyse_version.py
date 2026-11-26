"""Diagnostics of a recorded AutoML version, read from its saved artefacts.

Owner: Module 3. Every number of docs/10_LIMITATIONS_LOG.md for a version comes
from this script, so it can be re-derived:

    python scripts/analyse_version.py --version v0_1 --date 20261126

It reads the result files and validation probabilities written by
scripts/run_automl.py; it refits nothing and never reads the test block.
Slices use only the validation block (2015-H1).
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.automl.experiment import FEATURE_SETS, SEEDS, load_experiment_data, reference_scores  # noqa: E402
from src.config import TARGET  # noqa: E402
from src.utils.io import load_predictions, load_results  # noqa: E402


def search_trace(version, models, date):
    """Was the budget exhausted, and how flat is the objective?"""
    rows = []
    for fs in FEATURE_SETS:
        for m in models:
            for seed in SEEDS:
                r = load_results(f"{version}__{m}-{fs}__seed{seed}__{date}")
                values = np.array([t["value"] for t in r["trials"]])
                if values.size == 0:          # v0.3 runs no search
                    values = np.array([np.nan])
                best = int(np.nanargmax(values)) if r["trials"] else None
                rows.append({
                    "feature_set": fs, "model": m, "seed": seed,
                    "best_trial": best, "n_trials": len(r["trials"]),
                    "cv_best": np.nanmax(values), "cv_worst": np.nanmin(values),
                    "within_0.001_of_best": int((values >= np.nanmax(values) - 1e-3).sum()),
                    "folds": " ".join(f"{v:.4f}" for v in r["cv_folds"]),
                    "valid_roc": r["valid"]["roc_auc"],
                    "brier": r["valid"]["brier"], "brier_chance": r["valid"]["brier_chance"],
                    "ece": r["valid"]["ece"],
                })
    return pd.DataFrame(rows)


def slice_table(y, scores, groups):
    """AP of each score inside each slice, with the slice's own chance level."""
    rows = []
    for g in groups.dropna().unique():
        mask = (groups == g).to_numpy()
        if y[mask].sum() == 0:
            continue
        row = {"slice": g, "n": int(mask.sum()), "prevalence": y[mask].mean()}
        for name, s in scores.items():
            row[name] = average_precision_score(y[mask], s[mask])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("slice").reset_index(drop=True)


def reliability(y, p, n_bins=10):
    """Mean predicted vs observed default rate per decile of predicted risk."""
    bins = pd.qcut(p, n_bins, labels=False, duplicates="drop")
    df = pd.DataFrame({"bin": bins, "p": p, "y": y})
    return df.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean")).reset_index()


# Date of the recorded run of each earlier version, for the comparison columns.
PREVIOUS_DATES = {"v0_1": "20261126", "v0_2": "20261126", "v0_3": "20261126"}
V0_1_ORDER = ["logreg", "linear_svm", "decision_tree"]      # the order docs/10 v0.1 cites


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", default="v0_1")
    parser.add_argument("--date", required=True)
    parser.add_argument("--models", nargs="+", default=None, help="defaults to the version's MODELS")
    parser.add_argument("--seed", type=int, default=SEEDS[0], help="seed whose predictions are sliced")
    parser.add_argument("--top", default=None, help="model of the reliability table")
    args = parser.parse_args()
    if args.models is None:
        args.models = V0_1_ORDER if args.version == "v0_1" else list(
            importlib.import_module(f"src.automl.{args.version}").MODELS)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    print("=== search trace and calibration (validation block)")
    print(search_trace(args.version, args.models, args.date).to_string(index=False, float_format="%.4f"))

    data = load_experiment_data()
    valid = data["valid"]
    y = valid[TARGET].astype(int).to_numpy()
    refs = reference_scores(data)

    def preds(version, model, fs):
        date = args.date if version == args.version else PREVIOUS_DATES[version]
        return load_predictions(f"{version}__{model}-{fs}__seed{args.seed}__{date}")

    scores = {f"{m}-{fs}": preds(args.version, m, fs) for fs in FEATURE_SETS for m in args.models}
    if args.version == "v0_1":
        best = {k: scores[k] for k in ("logreg-approved", "logreg-extended", "decision_tree-extended")}
    else:
        best = {"v0_1 logreg-extended": preds("v0_1", "logreg", "extended")}
        if args.version == "v0_3":
            best["v0_2 lightgbm-extended"] = preds("v0_2", "lightgbm", "extended")
        best.update({k: v for k, v in scores.items() if k.endswith("extended")})
    best["int_rate"] = refs["int_rate"]

    print(f"\n=== AP by issue month, seed {args.seed}")
    print(slice_table(y, best, valid["issue_d"].dt.strftime("%Y-%m")).to_string(index=False, float_format="%.4f"))

    print(f"\n=== AP inside each lender grade, seed {args.seed} (ranking within a grade)")
    print(slice_table(y, best, valid["grade"]).to_string(index=False, float_format="%.4f"))

    for col in ("verification_status", "home_ownership"):
        print(f"\n=== AP by {col}, seed {args.seed}")
        print(slice_table(y, best, valid[col]).to_string(index=False, float_format="%.4f"))

    top = args.top or ("logreg-extended" if args.version == "v0_1" else f"{args.models[-1]}-extended")
    print(f"\n=== reliability by decile, {top} seed {args.seed}")
    print(reliability(y, scores[top]).to_string(index=False, float_format="%.4f"))

    print("\n=== agreement of the extended models (Spearman on validation)")
    frame = {f"{m}-extended": scores[f"{m}-extended"] for m in args.models}
    if args.version != "v0_1":
        frame["v0_1 logreg-extended"] = best["v0_1 logreg-extended"]
    frame["int_rate"] = refs["int_rate"]
    print(pd.DataFrame(frame).corr(method="spearman").to_string(float_format="%.3f"))
    print("\nThe test block was not read.")


if __name__ == "__main__":
    main()
