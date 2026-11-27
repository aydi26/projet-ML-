"""Data-driven feature selection, as a check on the feature sets. Owner: Module 3.

The project selects features by domain review: Module 1's point-in-time
allowlist (approved set), and a sensitivity set of 21 origination-time fields
(extended set). The only fitted selection step is `DropCorrelatedColumns`, a
redundancy filter. The course (LAB 4) names three families of data-driven
selection; this module runs one representative of each on the extended set and
asks:

    does a filter, a wrapper or an embedded method improve on keeping every
    extended column, with the v0.1 logistic regression?

It changes no version and no winner.

Methods (all placed INSIDE the pipeline, after preprocessing and
decorrelation, so they are refitted on each fold's training rows only):
  filter     SelectKBest(f_classif, k): ANOVA F-score of each encoded column.
             Chosen over mutual information because the latter's k-NN
             estimator is too slow on 230,000-row folds for the budget.
  wrapper    RFE(logistic regression, n_features_to_select=k, step=5): drops
             the columns with the smallest coefficients, refitting each time.
  embedded   SelectFromModel(L1 logistic regression, C): keeps the columns
             with a non-zero L1 coefficient.

Selecting before the cross-validation, on all the training rows, would let
each fold's validation rows choose the columns (LAB 4, Q5). The pipeline makes
that impossible: `cross_validate` clones and refits every step per fold.

The classifier is the v0.1 logistic regression with the C its TPE search
chose for the same seed and feature set, so the only thing that varies is the
selection step.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.automl.pipeline import _check_folds, cross_validate
from src.models.classical import build_model

# Fixed before any score is read. k counts encoded columns after decorrelation;
# values above that count are capped (`all` is the no-selection reference).
FILTER_K = (5, 10, 20, 30)
WRAPPER_K = (10, 20)
EMBEDDED_C = (0.001, 0.01, 0.1)


def _l1(C: float, seed: int) -> LogisticRegression:
    return LogisticRegression(C=C, l1_ratio=1.0, solver="liblinear", max_iter=1000, random_state=seed)


def candidates(seed: int) -> list[tuple[str, str, Any]]:
    """(method, setting, selector or None) for every configuration, in report order."""
    out: list[tuple[str, str, Any]] = [("none", "all columns", None)]
    out += [("filter", f"k={k}", SelectKBest(f_classif, k=k)) for k in FILTER_K]
    out += [("wrapper", f"k={k}", RFE(LogisticRegression(solver="liblinear", max_iter=1000, random_state=seed),
                                      n_features_to_select=k, step=5)) for k in WRAPPER_K]
    out += [("embedded", f"C={c}", SelectFromModel(_l1(c, seed))) for c in EMBEDDED_C]
    return out


def with_selector(base: Pipeline, selector) -> Pipeline:
    """Insert `selector` just before the classifier of a classical.build_model pipeline."""
    if selector is None:
        return base
    steps = list(base.steps)
    return Pipeline(steps[:-1] + [("select", selector), steps[-1]])


def _keeps_everything(selector, n_columns: int) -> bool:
    """A k at or above the column count selects nothing: it duplicates the reference."""
    if isinstance(selector, SelectKBest):
        return selector.k == "all" or selector.k >= n_columns
    if isinstance(selector, RFE):
        return selector.n_features_to_select >= n_columns
    return False


def selected_columns(fitted: Pipeline) -> list[str]:
    """Names of the encoded columns the fitted pipeline's classifier receives."""
    names = np.asarray(fitted.named_steps["preprocessor"].get_feature_names_out())
    names = names[fitted.named_steps["decorrelate"].keep_]
    if "select" in fitted.named_steps:
        names = names[fitted.named_steps["select"].get_support()]
    return names.tolist()


def compare_selection(
    X, y, *, cv, numeric: list[str], categorical: list[str], seed: int, C: float,
) -> dict[str, Any]:
    """Mean fold AP of every configuration; each refitted once on all of X to name its columns.

    Returns the ranked table and the fitted pipelines (keyed by "method setting").
    """
    y = np.asarray(y).astype(int)
    folds = _check_folds(cv, len(X))
    reference = build_model("logreg", numeric, categorical, seed=seed, C=C).fit(X, y)
    all_columns = selected_columns(reference)
    n_columns = len(all_columns)

    rows, fitted, skipped = [], {}, []
    for method, setting, selector in candidates(seed):
        if selector is not None and _keeps_everything(selector, n_columns):
            skipped.append(f"{method} {setting}")
            continue
        model = with_selector(build_model("logreg", numeric, categorical, seed=seed, C=C), selector)
        start = time.perf_counter()
        key = f"{method} {setting}"
        try:
            scores = cross_validate(model, X, y, folds, metric="pr_auc")
            model.fit(X, y)
        except ValueError as err:
            # An L1 penalty strong enough to zero every coefficient leaves the
            # classifier no column. Recorded as a result, not hidden.
            if "0 feature(s)" not in str(err):
                raise
            rows.append({"method": method, "setting": setting, "n_columns": 0,
                         "cv_mean": float("nan"), "cv_std": float("nan"),
                         "seconds": round(time.perf_counter() - start, 1),
                         "dropped": list(all_columns), "note": "selects no column in at least one fold"})
            continue
        cols = selected_columns(model)
        fitted[key] = model
        rows.append({
            "method": method, "setting": setting, "n_columns": len(cols),
            "cv_mean": float(np.mean(scores)), "cv_std": float(np.std(scores)),
            **{f"fold_{k}": s for k, s in enumerate(scores)},
            "seconds": round(time.perf_counter() - start, 1),
            "dropped": sorted(set(all_columns) - set(cols)),
        })
    table = pd.DataFrame(rows).sort_values("cv_mean", ascending=False, ignore_index=True)
    return {"table": table, "fitted": fitted, "n_columns": n_columns, "skipped": skipped}
