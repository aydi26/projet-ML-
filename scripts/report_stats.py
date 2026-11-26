"""Descriptive statistics quoted in the Week-1 and Week-2 reports.

    python scripts/report_stats.py

Writes experiments/results/report_stats.json.

Rule: every statistic that involves the TARGET is computed on the training
block only. Schema-level facts (is a column empty, when was it first collected)
use no label and are computed on the whole cohort.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import RESULTS, TARGET  # noqa: E402
from src.data.cohort import load_cohort  # noqa: E402
from src.features.engineering import engineer_features  # noqa: E402
from src.validation.splits import add_split_column  # noqa: E402

UNIVARIATE = [
    "int_rate", "fico_range_low", "annual_inc", "acc_open_past_24mths", "dti",
    "mort_acc", "inq_last_6mths", "revol_util", "open_acc", "delinq_2yrs",
    "installment",
]


def _gap(train: pd.DataFrame, col: str) -> dict:
    """Default rate when `col` is missing vs present, raw and vintage-adjusted.

    The adjusted gap is the within-month gap averaged over issue months,
    weighted by the number of missing rows in each month.
    """
    isna, y = train[col].isna(), train[TARGET]
    month = train["issue_d"].dt.to_period("M")
    cells = (
        pd.DataFrame({"m": month, "na": isna, "y": y})
        .groupby(["m", "na"])["y"].agg(["mean", "size"])
    )
    wide = cells["mean"].unstack().dropna()
    weights = cells["size"].unstack().loc[wide.index, True]
    by_year = (
        pd.DataFrame({"yr": train["issue_d"].dt.year, "na": isna, "y": y})
        .groupby(["yr", "na"])["y"].mean().unstack()
    )
    return {
        "missing_pct": 100 * isna.mean(),
        "rate_missing": 100 * y[isna].mean(),
        "rate_present": 100 * y[~isna].mean(),
        "gap_raw_pp": 100 * (y[isna].mean() - y[~isna].mean()),
        "gap_vintage_adjusted_pp": 100 * float(np.average(wide[True] - wide[False], weights=weights)),
        "gap_by_year_pp": {
            int(k): 100 * float(v) for k, v in (by_year[True] - by_year[False]).items()
        },
    }


def _conditioning(X: pd.DataFrame) -> dict:
    """Condition number of the standardised matrix, and the worst VIF."""
    Z = X.dropna()
    Z = (Z - Z.mean()) / Z.std()
    cond = float(np.linalg.cond(Z.to_numpy()))
    vif = float(np.diag(np.linalg.inv(Z.corr().to_numpy())).max()) if cond < 1e6 else None
    return {"columns": list(X.columns), "n": len(Z), "cond": cond, "max_vif": vif}


def main() -> int:
    raw = load_cohort()
    out: dict = {"cohort_shape": list(raw.shape)}

    # ---- schema facts: no label involved -----------------------------------
    miss = 100 * raw.isna().mean()
    month = raw["issue_d"].dt.to_period("M")
    out["fully_empty"] = sorted(miss[miss == 100].index)
    nun = raw.nunique(dropna=True)
    out["constant"] = sorted(nun[nun == 1].index)
    out["first_collected_2015_12"] = sorted(
        c for c in raw.columns
        if 90 < miss[c] < 100 and str(month[raw[c].notna()].min()) == "2015-12"
    )
    rest = miss.drop(out["fully_empty"] + out["first_collected_2015_12"])
    out["missing_pct_remaining"] = rest[rest > 0].sort_values(ascending=False).round(2).to_dict()
    rec = raw["mths_since_last_record"].isna()
    out["last_record_missing_rows"] = int(rec.sum())
    out["last_record_missing_with_pub_rec_positive"] = int((rec & (raw["pub_rec"] > 0)).sum())
    out["last_record_present_with_pub_rec_zero"] = int((~rec & (raw["pub_rec"] == 0)).sum())
    in_2015 = raw["issue_d"].dt.year == 2015
    out["desc_2015_present_of_total"] = [int(raw.loc[in_2015, "desc"].notna().sum()), int(in_2015.sum())]
    for c in ("tot_cur_bal", "mort_acc"):
        by_month = 100 * raw[c].isna().groupby(month).mean()
        out[f"{c}_missing_pct_2012"] = {
            str(k): round(float(v), 2) for k, v in by_month.items() if k.year == 2012
        }
        out[f"{c}_missing_pct_from_2013"] = 100 * float(
            raw.loc[raw["issue_d"].dt.year >= 2013, c].isna().mean()
        )
    out["volume_by_month"] = {str(k): int(v) for k, v in month.value_counts().sort_index().items()}

    # ---- label facts: training block only ----------------------------------
    train = add_split_column(engineer_features(raw))
    train = train[train["split"] == "train"]
    y = train[TARGET]
    by_m = 100 * y.groupby(train["issue_d"].dt.to_period("M")).mean()
    out["train_default_by_month"] = {str(k): round(float(v), 2) for k, v in by_m.items()}
    by_q = 100 * y.groupby(train["issue_d"].dt.to_period("Q")).mean()
    out["train_default_by_quarter"] = {str(k): round(float(v), 2) for k, v in by_q.items()}
    out["train_default_by_grade"] = (100 * y.groupby(train["grade"]).mean()).round(2).to_dict()
    out["missing_vs_target"] = {
        c: _gap(train, c)
        for c in ("emp_length", "mths_since_last_record", "mths_since_last_delinq",
                  "tot_cur_bal", "mort_acc")
    }
    univariate = {}
    for c in UNIVARIATE:
        ok = train[c].notna()
        auc = float(roc_auc_score(y[ok], train.loc[ok, c]))
        sign = 1 if auc >= 0.5 else -1
        univariate[c] = {
            "ap": float(average_precision_score(y[ok], sign * train.loc[ok, c])),
            "auc": max(auc, 1 - auc),
            "direction": "higher" if sign > 0 else "lower",
        }
    out["univariate_train"] = univariate

    low, high = train["fico_range_low"], train["fico_range_high"]
    levels = {g: i for i, g in enumerate(sorted(train["sub_grade"].dropna().unique()))}
    out["collinearity_train"] = {
        "fico_gap_counts": {str(k): int(v) for k, v in (high - low).value_counts().items()},
        "fico_r": float(low.corr(high)),
        "loan_amnt_installment_r": float(train["loan_amnt"].corr(train["installment"])),
        "int_rate_sub_grade_r": float(train["int_rate"].corr(train["sub_grade"].map(levels).astype(float))),
        "baseline_numeric": _conditioning(
            train[["annual_inc", "fico_range_low", "fico_range_high", "fico_mean"]]
        ),
        "baseline_numeric_one_fico": _conditioning(train[["annual_inc", "fico_range_low"]]),
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "report_stats.json"
    path.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(out, default=float))
    print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
