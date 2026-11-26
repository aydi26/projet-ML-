"""What every AutoML version shares: data, feature sets, references, recording.

Owner: Module 3. Used by v0_1, v0_2 and v0_3 so that the three versions read
the same blocks, the same feature sets, the same folds and are compared to the
same references - the "identical everything else" rule of doc 07 section 2.2.

    data = load_experiment_data()
    cols = feature_columns("approved", data["train"])
    refs = reference_scores(data)
    ...run_automl(...)...
    record_version(results, version="v0_1", feature_set="approved", ...)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.config import SEED
from src.data.cohort import load_cohort
from src.evaluation.metrics import compare
from src.features.engineering import engineer_features, select_feature_columns
from src.features.preprocessing import make_xy
from src.models.baseline import build_baseline
from src.utils import io
from src.validation.leakage import assert_no_leaky_columns, assert_temporal_order
from src.validation.splits import add_split_column, rolling_origin_folds, train_frame

# The 21 candidate origination-time fields of the week-2 sensitivity run, NOT
# yet signed off by Module 1. Must stay identical to scripts/run_baseline.py
# (EXTENDED_NUMERIC / EXTENDED_CATEGORICAL); a test enforces it.
EXTENDED_NUMERIC = [
    "annual_inc", "fico_range_low", "dti", "revol_util", "revol_bal",
    "open_acc", "total_acc", "inq_last_6mths", "delinq_2yrs", "pub_rec",
    "pub_rec_bankruptcies", "mort_acc", "acc_open_past_24mths", "tot_cur_bal",
    "loan_amnt", "emp_length_num", "credit_history_months", "loan_to_income",
]
EXTENDED_CATEGORICAL = ["home_ownership", "purpose", "verification_status"]

FEATURE_SETS = ("approved", "extended")

# Three seeds: the week-1 success criterion asks for an improvement in at least
# two of three. 42 is the project seed; the other two are fixed here, before
# any result is seen, so they cannot be picked for being lucky.
SEEDS = (42, 43, 44)


def load_experiment_data() -> dict[str, Any]:
    """Tagged cohort, the train and validation blocks, and the CV folds.

    The test block is split off and dropped here: no AutoML version can read it.
    """
    tagged = add_split_column(engineer_features(load_cohort()))
    train = train_frame(tagged)
    valid = tagged.loc[tagged["split"] == "valid"]
    test_dates = tagged.loc[tagged["split"] == "test", "issue_d"]
    assert_temporal_order(train["issue_d"], valid["issue_d"], test_dates)
    folds = rolling_origin_folds(tagged)          # positions into `train`
    return {"train": train, "valid": valid, "folds": folds}


def feature_columns(feature_set: str, train: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(numeric, categorical) for a named feature set.

    "approved" is Module 1's allowlist, chosen from the training block only.
    "extended" is the week-2 sensitivity set; it is reported as a sensitivity,
    never as the headline, until Module 1 signs those fields off.
    """
    if feature_set == "approved":
        numeric, categorical = select_feature_columns(train)
    elif feature_set == "extended":
        numeric = [c for c in EXTENDED_NUMERIC if c in train.columns]
        categorical = [c for c in EXTENDED_CATEGORICAL if c in train.columns]
        missing = set(EXTENDED_NUMERIC + EXTENDED_CATEGORICAL) - set(numeric + categorical)
        if missing:
            raise KeyError(f"extended feature set: columns absent from the cohort {sorted(missing)}")
    else:
        raise ValueError(f"Unknown feature set {feature_set!r}. Choose from {FEATURE_SETS}.")
    assert_no_leaky_columns(train[numeric + categorical], context=f"{feature_set} features")
    return numeric, categorical


def _min_max(values: pd.Series) -> np.ndarray:
    """Monotone rescale to [0, 1]. Ranking metrics are unchanged by it."""
    raw = values.to_numpy(dtype=float)
    return (raw - raw.min()) / (raw.max() - raw.min())


def reference_scores(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """Validation scores of the three references every version is compared to.

    baseline   the week-2 logistic regression on the approved features (C = 1),
               refitted here exactly as scripts/run_baseline.py does it
    grade      Lending Club's grade, A..G mapped to 0..6 using training levels
    int_rate   Lending Club's interest rate

    grade and int_rate are grey-zone fields used as references only, never as
    features (week-2 report section 4). They are orderings, not probabilities:
    use them for ranking metrics only.
    """
    train, valid = data["train"], data["valid"]
    numeric, categorical = feature_columns("approved", train)
    X_train, y_train = make_xy(train, numeric, categorical)
    X_valid, _ = make_xy(valid, numeric, categorical)
    baseline = build_baseline(numeric, categorical, y_train).fit(X_train, y_train)
    classes = list(baseline.classes_)

    order = {g: i for i, g in enumerate(sorted(train["grade"].dropna().unique()))}
    grade, rate = valid["grade"].map(order), valid["int_rate"]
    if grade.isna().any() or rate.isna().any():
        raise ValueError("grade or int_rate is missing on validation rows; references need every row.")
    return {
        "baseline": baseline.predict_proba(X_valid)[:, classes.index(1)],
        "grade": _min_max(grade),
        "int_rate": _min_max(rate),
    }


def compare_to_references(
    y_valid, p_valid, references: dict[str, np.ndarray], *, seed: int, n_boot: int = 1000
) -> dict[str, dict[str, Any]]:
    """Paired bootstrap of the model against each reference, on the same rows.

    `difference` > 0 means the model ranks better. The decision rule of doc 07
    section 2.4 reads `excludes_zero`: overlapping individual intervals are not
    the test.
    """
    return {
        name: compare(y_valid, p_valid, ref, metric="pr_auc", n_boot=n_boot, seed=seed)
        for name, ref in references.items()
    }


def record_version(
    results: dict[str, dict[str, Any]],
    *,
    version: str,
    feature_set: str,
    columns: tuple[list[str], list[str]],
    seed: int,
    n_trials: int,
    date: str,
    comparisons: dict[str, dict[str, dict[str, Any]]],
    overwrite: bool = False,
) -> list[str]:
    """Write one config, one result and one prediction file per model.

    The run id carries the feature set in its model field, e.g.
    v0_1__logreg-approved__seed42__20261126.
    """
    rids = []
    for model, r in results.items():
        rid = io.run_id(version, f"{model}-{feature_set}", seed, date)
        io.save_config(
            {
                "version": version,
                "model": model,
                "feature_set": feature_set,
                "numeric": columns[0],
                "categorical": columns[1],
                "seed": seed,
                "n_trials": n_trials,
                "n_folds": r["n_folds"],
                "metric": "pr_auc",
                "best_params": r["best_params"],
            },
            rid,
            overwrite=overwrite,
        )
        io.save_results(
            {key: r[key] for key in (
                "best_params", "cv_mean", "cv_std", "cv_folds", "n_trials", "n_folds",
                "valid", "valid_ci", "train_metric", "seconds", "trials",
            )} | {"compare": comparisons[model]} | ({"extra": r["extra"]} if "extra" in r else {}),
            rid,
        )
        io.save_predictions(r["p_valid"], rid)
        rids.append(rid)
    return rids


def summarise_seeds(per_seed: dict[int, dict[str, dict[str, Any]]]) -> pd.DataFrame:
    """One row per model: mean validation AP over seeds, and wins per reference.

    `wins_<ref>` counts the seeds where the paired interval against that
    reference lies entirely above zero; the week-1 criterion asks for 2 of 3.
    """
    rows = []
    models = next(iter(per_seed.values())).keys()
    for model in models:
        runs = [per_seed[s][model] for s in per_seed]
        row = {
            "model": model,
            "valid_ap_mean": float(np.mean([r["valid_ci"][0] for r in runs])),
            "valid_ap_min": float(np.min([r["valid_ci"][0] for r in runs])),
            "valid_ap_max": float(np.max([r["valid_ci"][0] for r in runs])),
            "cv_ap_mean": float(np.mean([r["cv_mean"] for r in runs])),
            "train_ap_mean": float(np.mean([r["train_metric"] for r in runs])),
            "n_seeds": len(runs),
        }
        for ref in runs[0]["compare"]:
            diffs = [r["compare"][ref]["difference"] for r in runs]
            row[f"diff_{ref}_mean"] = float(np.mean(diffs))
            row[f"wins_{ref}"] = sum(
                r["compare"][ref]["excludes_zero"] and r["compare"][ref]["difference"] > 0
                for r in runs
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("valid_ap_mean", ascending=False, ignore_index=True)


__all__ = [
    "EXTENDED_CATEGORICAL", "EXTENDED_NUMERIC", "FEATURE_SETS", "SEED", "SEEDS",
    "compare_to_references", "feature_columns", "load_experiment_data",
    "record_version", "reference_scores", "summarise_seeds",
]
