"""Fit and score the Week-2 baseline. Owner: Module 2.

    python scripts/run_baseline.py              # approved feature set
    python scripts/run_baseline.py --extended   # + the bureau-field sensitivity

This is the committed path that produces every number in
`docs/05_BASELINE_CARD.md`. Before it existed the card quoted figures to six
decimals with nothing in the repository able to regenerate them.

What it will not do:
  - touch the test block. The test set is scored once, in week 4, after every
    selection decision is frozen. Everything here is train -> validation.
  - fit anything outside the Pipeline. The preprocessor is handed to the
    Pipeline unfitted and only ever sees training rows.

Calibration note: the protocol fits the calibrator on validation, so measuring
its effect on the same rows would be optimistic. The validation block is
therefore cut in two by date - the calibrator is fitted on the earlier half and
scored on the later half - which keeps the estimate honest and keeps the
temporal ordering intact.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import META_COLUMNS, RESULTS, SEED, TARGET  # noqa: E402
from src.data.cohort import load_cohort  # noqa: E402
from src.evaluation.calibration import calibration_table  # noqa: E402
from src.evaluation.metrics import bootstrap_ci, compare, evaluate  # noqa: E402
from src.features.engineering import engineer_features, select_feature_columns  # noqa: E402
from src.features.preprocessing import make_xy  # noqa: E402
from src.models.baseline import build_baseline, build_trivial_baselines, calibrate  # noqa: E402
from src.utils.seeds import set_all_seeds  # noqa: E402
from src.validation.leakage import (  # noqa: E402
    assert_no_duplicate_rows_across_splits,
    assert_no_leaky_columns,
    assert_temporal_order,
)
from src.validation.splits import add_split_column, split_report  # noqa: E402

# Origination-time fields whose Lending Club definitions place them at the
# credit pull or in the loan request. NOT yet signed off by Module 1, so this
# set is reported as a sensitivity run and never as the headline baseline.
EXTENDED_NUMERIC = [
    "annual_inc", "fico_range_low", "dti", "revol_util", "revol_bal",
    "open_acc", "total_acc", "inq_last_6mths", "delinq_2yrs", "pub_rec",
    "pub_rec_bankruptcies", "mort_acc", "acc_open_past_24mths", "tot_cur_bal",
    "loan_amnt", "emp_length_num", "credit_history_months", "loan_to_income",
]
EXTENDED_CATEGORICAL = ["home_ownership", "purpose", "verification_status"]


def _positive_proba(estimator, X) -> np.ndarray:
    classes = list(estimator.classes_)
    return np.asarray(estimator.predict_proba(X))[:, classes.index(1)]


def _fit_and_score(name, numeric, categorical, frames, results):
    """Fit on train, score validation. Never looks at test."""
    train, valid = frames["train"], frames["valid"]
    X_train, y_train = make_xy(train, numeric, categorical)
    X_valid, y_valid = make_xy(valid, numeric, categorical)

    model = build_baseline(numeric, categorical, y_train)
    model.fit(X_train, y_train)

    p_valid = _positive_proba(model, X_valid)
    scores = evaluate(y_valid, p_valid)
    point, lo, hi = bootstrap_ci(y_valid, p_valid, "pr_auc", n_boot=1000, seed=SEED)
    scores["pr_auc_ci"] = [round(lo, 4), round(hi, 4)]
    scores["n_features_in"] = len(numeric) + len(categorical)
    scores["n_features_encoded"] = int(
        model.named_steps["classifier"].coef_.shape[1]
    )
    results[name] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in scores.items()}

    # Lift over the block's own chance level. Average precision is not
    # comparable across blocks of different prevalence: validation scores
    # higher than train here only because 15.12% > 13.25%, and the lift shows
    # the model is in fact slightly WEAKER out of time. Do not write that
    # inversion up as evidence of generalisation.
    p_train = _positive_proba(model, X_train)
    train_scores = evaluate(y_train, p_train)
    scores["lift_valid"] = round(scores["pr_auc"] / scores["pr_auc_chance"], 4)
    scores["pr_auc_train"] = round(train_scores["pr_auc"], 6)
    scores["lift_train"] = round(train_scores["pr_auc"] / train_scores["pr_auc_chance"], 4)

    print(f"\n[{name}] {len(numeric)} numeric + {len(categorical)} categorical "
          f"-> {scores['n_features_encoded']} encoded columns")
    print(f"  validation average precision {point:.4f}  95% CI [{lo:.4f}, {hi:.4f}]"
          f"   (chance {scores['pr_auc_chance']:.4f})")
    print(f"  lift over chance: train {scores['lift_train']:.3f}x  ->  "
          f"validation {scores['lift_valid']:.3f}x"
          f"   (train AP {scores['pr_auc_train']:.4f} at {train_scores['pr_auc_chance']:.4f} chance)")
    print(f"  ROC-AUC {scores['roc_auc']:.4f}   Brier {scores['brier']:.4f}"
          f"   ECE {scores['ece']:.4f}")
    return model, p_valid, y_valid


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--extended", action="store_true",
                    help="also run the unapproved bureau-field sensitivity")
    args = ap.parse_args()

    set_all_seeds(SEED)
    results: dict[str, object] = {"seed": SEED}

    print("loading the cohort...")
    cohort = engineer_features(load_cohort())
    tagged = add_split_column(cohort)
    del cohort

    report = split_report(tagged)
    print("\n" + report.to_string(index=False))
    results["split_report"] = json.loads(report.to_json(orient="records"))

    frames = {s: tagged[tagged["split"] == s] for s in ("train", "valid", "test")}
    assert_temporal_order(
        frames["train"]["issue_d"], frames["valid"]["issue_d"], frames["test"]["issue_d"]
    )
    print("\n[guard] temporal order holds: max(train) < min(valid) < max(valid) < min(test)")

    # Selected on the TRAINING block only. `select_feature_columns` drops
    # categoricals above a cardinality threshold, and counting distinct levels
    # over the tagged frame would take that decision with validation and test
    # rows visible. It changes nothing at the default threshold here, but the
    # decision must not be able to see held-out data.
    numeric, categorical = select_feature_columns(frames["train"])
    assert_no_leaky_columns(tagged[numeric + categorical], context="feature matrix")
    # The duplicate guard runs over the full borrower attribute set, not over
    # the six modelling features. On six coarse features 32,308 "duplicate"
    # groups cross a split boundary, which is not leakage - it is two different
    # borrowers in the same income and FICO band. Only a match across every
    # attribute is evidence of the same application appearing twice.
    attributes = [c for c in tagged.columns if c not in META_COLUMNS] + ["split"]
    assert_no_duplicate_rows_across_splits(tagged[attributes])
    print("[guard] no blacklisted column in the feature matrix")
    print(f"[guard] no duplicate row across {len(attributes) - 1} attributes crosses a split")
    print(f"[features] approved set: {sorted(numeric + categorical)}")
    results["approved_features"] = {"numeric": numeric, "categorical": categorical}

    # ---- trivial references ------------------------------------------------
    X_train, y_train = make_xy(frames["train"], numeric, categorical)
    X_valid, y_valid = make_xy(frames["valid"], numeric, categorical)
    print("\n--- trivial references (validation) ---")
    for label, model in build_trivial_baselines(X_train, y_train).items():
        p = _positive_proba(model, X_valid)
        s = evaluate(y_valid, p)
        results[label] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()}
        print(f"  {label:<18} AP {s['pr_auc']:.4f}  ROC-AUC {s['roc_auc']:.4f}  "
              f"accuracy {s['accuracy']:.4f}")

    # ---- the lender's own opinion, as a reference ranking ------------------
    print("\n--- the lender's own assessment (grey-zone reference, not a model) ---")
    grade_order = {g: i for i, g in enumerate(sorted(frames["train"]["grade"].dropna().unique()))}
    for label, series in (
        ("lc_grade", frames["valid"]["grade"].map(grade_order)),
        ("lc_int_rate", frames["valid"]["int_rate"]),
    ):
        mask = series.notna().to_numpy()
        raw = series[mask].to_numpy(dtype=float)
        # Min-max only to obtain a score in [0,1]; the transform is monotone so
        # the RANKING metrics are exact. Brier, ECE and the threshold metrics
        # would be meaningless for a rescaled grade, so they are not stored:
        # a grade is an ordering, not a probability of default.
        p = (raw - raw.min()) / (raw.max() - raw.min())
        s = evaluate(y_valid[mask], p)
        results[label] = {
            "pr_auc": round(s["pr_auc"], 6),
            "roc_auc": round(s["roc_auc"], 6),
            "pr_auc_chance": round(s["pr_auc_chance"], 6),
            "n": s["n"],
            "note": "ranking metrics only - a grade is an ordering, not a calibrated probability",
        }
        print(f"  {label:<18} AP {s['pr_auc']:.4f}  ROC-AUC {s['roc_auc']:.4f}  n={s['n']:,}")

    # ---- the baseline ------------------------------------------------------
    print("\n--- logistic-regression baseline, approved features ---")
    model, p_valid, y_valid = _fit_and_score(
        "baseline_logreg", numeric, categorical, frames, results
    )

    # paired comparison against the lender's grade, on the rows both can score
    grade_valid = frames["valid"]["grade"].map(grade_order)
    both = grade_valid.notna().to_numpy()
    graw = grade_valid[both].to_numpy(dtype=float)
    cmp = compare(
        y_valid[both],
        p_valid[both],
        (graw - graw.min()) / (graw.max() - graw.min()),
        metric="pr_auc", n_boot=1000, seed=SEED,
    )
    results["baseline_vs_grade"] = {k: (round(v, 6) if isinstance(v, float) else v)
                                    for k, v in cmp.items()}
    print(f"  baseline - grade, paired bootstrap on average precision: "
          f"{cmp['difference']:+.4f} "
          f"[{cmp['lower']:+.4f}, {cmp['upper']:+.4f}]  "
          f"excludes zero: {cmp['excludes_zero']}")

    # ---- calibration, fitted on the earlier half of validation -------------
    print("\n--- calibration (sigmoid), fitted on 2015-H1a, scored on 2015-H1b ---")
    cut = frames["valid"]["issue_d"].quantile(0.5)
    early = (frames["valid"]["issue_d"] <= cut).to_numpy()
    late = ~early
    calibrator = calibrate(
        model,
        make_xy(frames["valid"][early], numeric, categorical)[0],
        y_valid[early],
    )
    p_late_raw = p_valid[late]
    p_late_cal = np.asarray(calibrator(p_late_raw), dtype=float)
    before = evaluate(y_valid[late], p_late_raw)
    after = evaluate(y_valid[late], p_late_cal)
    results["calibration"] = {
        "cut_date": str(cut.date()),
        "n_fit": int(early.sum()),
        "n_eval": int(late.sum()),
        "before": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in before.items()},
        "after": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in after.items()},
    }
    print(f"  fitted on {early.sum():,} rows, scored on {late.sum():,}")
    print(f"  Brier {before['brier']:.5f} -> {after['brier']:.5f}   "
          f"ECE {before['ece']:.5f} -> {after['ece']:.5f}   "
          f"AP {before['pr_auc']:.4f} -> {after['pr_auc']:.4f}")
    table = calibration_table(y_valid[late], p_late_cal, n_bins=10)
    print("\n" + table.to_string(index=False))
    results["calibration"]["table"] = json.loads(table.to_json(orient="records"))

    # ---- optional sensitivity on unapproved origination-time fields --------
    if args.extended:
        print("\n--- SENSITIVITY: origination-time bureau fields, NOT signed off by Module 1 ---")
        numeric_ext = [c for c in EXTENDED_NUMERIC if c in tagged.columns]
        categorical_ext = [c for c in EXTENDED_CATEGORICAL if c in tagged.columns]
        missing = sorted(set(EXTENDED_NUMERIC + EXTENDED_CATEGORICAL) - set(tagged.columns))
        if missing:
            print(f"  (absent from the cohort, skipped: {missing})")
        _, p_ext, y_ext = _fit_and_score(
            "sensitivity_extended", numeric_ext, categorical_ext, frames, results
        )
        # "Beats" and "matches" are claims about a difference, so test them:
        # paired bootstrap on the same rows, against both lender references.
        for label, series in (
            ("grade", frames["valid"]["grade"].map(grade_order)),
            ("int_rate", frames["valid"]["int_rate"]),
        ):
            mask = series.notna().to_numpy()
            ref = series[mask].to_numpy(dtype=float)
            cmp = compare(
                y_ext[mask],
                p_ext[mask],
                (ref - ref.min()) / (ref.max() - ref.min()),
                metric="pr_auc", n_boot=1000, seed=SEED,
            )
            results[f"sensitivity_vs_{label}"] = {
                k: (round(v, 6) if isinstance(v, float) else v) for k, v in cmp.items()
            }
            print(f"  sensitivity - {label}, paired bootstrap on average precision: "
                  f"{cmp['difference']:+.4f} [{cmp['lower']:+.4f}, {cmp['upper']:+.4f}]  "
                  f"excludes zero: {cmp['excludes_zero']}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "week2_baseline.json"
    out.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    print(f"\nwrote {out.relative_to(ROOT)}")
    print("No model was scored on the test block. That happens once, in week 4.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
