"""AutoML v0.3 - Ensemble. Step 3.5. Owner: M3.

    Limitation of v0.2 that motivated this version (docs/10_LIMITATIONS_LOG.md):
    L2.4  the strong models are near copies of each other (rank agreement
          0.91-0.965), so whether combining them helps is an open question that
          only a measured ensemble answers.
    L2.2  the random forest enters as a member; the stacking weights, not an
          assumption, show whether it earns its place.

    Members        the best v0.1 family (logreg) and both v0.2 families
                   (random forest, LightGBM), with the hyperparameters their
                   own 30-trial searches chose for this seed and feature set
    Combinations   average (nothing learned) and stacking (logistic regression
                   on the member logits), see src/models/ensemble.py
    Meta-features  out-of-fold predictions on the four disjoint rolling-origin
                   windows, 2013-H1 to 2014-H2: every row is predicted by a
                   member fitted on earlier months only
    Search         none. The members are not re-tuned, and the only parameters
                   v0.3 learns are the stacking weights, so the equal-budget
                   rule of doc 07 section 2.1 is not broken in its favour
    Reference      LightGBM v0.2 on the same feature set and seed: the version
                   to beat

Validation probabilities of the members are read from their recorded v0.1 and
v0.2 runs rather than refitted: they are the same models (same code, seed and
hyperparameters, refitted on the whole training block), and the comparison with
v0.2 is then on exactly the predictions v0.2 reported.

Results and the limitations THIS version introduces go in
docs/10_LIMITATIONS_LOG.md.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from src.automl.experiment import compare_to_references, record_version
from src.automl.pipeline import _metric_fn
from src.evaluation.metrics import bootstrap_ci, evaluate
from src.models import classical
from src.models.ensemble import COMBINATIONS, build_combiner, diversity_report, forward_scores, out_of_fold_predictions
from src.utils.io import load_predictions, load_results

VERSION = "v0_3"
MODELS = list(COMBINATIONS)

# member: (version, date of its recorded run)
MEMBERS = {
    "logreg": ("v0_1", "20261126"),
    "random_forest": ("v0_2", "20261126"),
    "lightgbm": ("v0_2", "20261126"),
}
PREDECESSOR = ("v0_2", "lightgbm", "20261126")


def _rid(version, model, feature_set, seed, date):
    return f"{version}__{model}-{feature_set}__seed{seed}__{date}"


def member_predictions(X_train, y_train, *, cv, seed, columns, feature_set):
    """Out-of-fold and validation probabilities of every member, as (n, k) matrices."""
    oof, valid, params, rows, window = {}, {}, {}, None, None
    for name, (version, date) in MEMBERS.items():
        rid = _rid(version, name, feature_set, seed, date)
        params[name] = load_results(rid)["best_params"]
        estimator = classical.build_model(name, *columns, seed=seed, **params[name])
        r, w, p = out_of_fold_predictions(estimator, X_train, y_train, cv)
        if rows is not None and not (np.array_equal(r, rows) and np.array_equal(w, window)):
            raise RuntimeError("Members were predicted on different rows.")
        rows, window, oof[name] = r, w, p
        valid[name] = load_predictions(rid)
    names = list(MEMBERS)
    return {
        "names": names, "params": params, "rows": rows, "window": window,
        "oof": np.column_stack([oof[n] for n in names]),
        "valid": np.column_stack([valid[n] for n in names]),
    }


def run(
    X_train,
    y_train,
    X_valid,
    y_valid,
    *,
    cv,
    n_trials: int,
    seed: int,
    columns: tuple[list[str], list[str]],
    feature_set: str,
    references: dict,
    date: str,
    overwrite: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run this version end to end and return its metrics.

    `n_trials` is accepted for a uniform command line and not used: v0.3 runs
    no search, and records n_trials = 0.
    """
    start = time.perf_counter()
    y_train = np.asarray(y_train).astype(int)
    y_valid = np.asarray(y_valid).astype(int)
    m = member_predictions(X_train, y_train, cv=cv, seed=seed, columns=columns, feature_set=feature_set)
    if m["valid"].shape[0] != y_valid.size:
        raise ValueError("Recorded member predictions do not match the validation block.")
    y_oof = y_train[m["rows"]]
    metric = _metric_fn("pr_auc")
    members_seconds = time.perf_counter() - start

    v, name, d = PREDECESSOR
    refs = {**references, "v0_2": load_predictions(_rid(v, name, feature_set, seed, d))}
    diversity = {
        "valid_rank_agreement": diversity_report(dict(zip(m["names"], m["valid"].T))).round(4).to_dict(),
        "oof_error_correlation": diversity_report(dict(zip(m["names"], m["oof"].T)), y_oof).round(4).to_dict(),
        "oof_member_ap": {n: float(metric(y_oof, m["oof"][:, i])) for i, n in enumerate(m["names"])},
    }

    results = {}
    for combination in COMBINATIONS:
        t = time.perf_counter()
        folds = forward_scores(combination, m["oof"], y_oof, m["window"], metric)
        combiner = build_combiner(combination).fit(m["oof"], y_oof)
        p_valid = combiner.predict_proba(m["valid"])
        point, lo, hi = bootstrap_ci(y_valid, p_valid, "pr_auc", n_boot=1000, seed=seed)
        results[combination] = {
            "best_params": {"members": m["names"], **combiner.params(), "member_params": m["params"]},
            "cv_mean": float(np.mean(folds)), "cv_std": float(np.std(folds)), "cv_folds": folds,
            "n_trials": 0, "n_folds": len(folds),
            "valid": evaluate(y_valid, p_valid), "valid_ci": [point, lo, hi],
            # AP on the out-of-fold rows the combiner was fitted on: in-sample
            # for the stacking weights, out-of-sample for the members.
            "train_metric": float(metric(y_oof, combiner.predict_proba(m["oof"]))),
            "seconds": round(members_seconds + time.perf_counter() - t, 1),
            "trials": [], "p_valid": p_valid, "extra": {"diversity": diversity},
        }
        results[combination]["compare"] = compare_to_references(y_valid, p_valid, refs, seed=seed)

    record_version(
        results, version=VERSION, feature_set=feature_set, columns=columns, seed=seed,
        n_trials=0, date=date, overwrite=overwrite,
        comparisons={c: r["compare"] for c, r in results.items()},
    )
    return results
