"""Ensemble learning. Owner: Module 3.

Step 3.5 - "Combine several algorithms for ensemble learning decision making".
Design recorded in docs/10_LIMITATIONS_LOG.md, version 0.3.

Two things to get right:

1. **Diversity.** An ensemble of near-identical models adds nothing.
   `diversity_report` measures it: rank agreement of the scores, and, when the
   labels are given, the correlation of the errors.

2. **Meta-features must be out-of-sample.** The meta-learner is trained on
   predictions the base learners did not fit on. sklearn's StackingClassifier
   needs a partition of the rows, which the rolling-origin folds are not (the
   first 12 months are never a validation window). What they do give is four
   **disjoint** validation windows (2013-H1 to 2014-H2), each predicted by a
   model trained only on earlier months. `out_of_fold_predictions` collects
   exactly those, and refuses folds whose windows overlap.

Two combination rules, so that the value of learning the weights is measured:

    average    the mean of the member probabilities; nothing is fitted
    stacking   a logistic regression on the logits of the member probabilities,
               fitted on the out-of-fold predictions

`forward_scores` gives each rule an honest fold score: window k is scored by a
combiner fitted on windows before k only, so stacking is never scored on the
rows that set its weights.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

from src.automl.pipeline import _positive_proba, _rows

COMBINATIONS = ("average", "stacking")
_EPS = 1e-6


def out_of_fold_predictions(estimator, X, y, folds):
    """Predictions of each fold's validation window by a model fitted on its training rows.

    Returns (rows, window, p): the positions into X of every predicted row, the
    index of the fold that predicted it, and the probability. Raises if two
    windows share a row, because a row would then carry two predictions.
    """
    y = np.asarray(y).astype(int)
    windows = np.concatenate([np.asarray(va) for _, va in folds])
    if np.unique(windows).size != windows.size:
        raise ValueError("Fold validation windows overlap: out-of-fold predictions need disjoint windows.")
    for k, (tr, va) in enumerate(folds):
        if np.intersect1d(tr, va).size:
            raise ValueError(f"Fold {k}: training and validation rows overlap.")

    rows, window, p = [], [], []
    for k, (tr, va) in enumerate(folds):
        va = np.asarray(va)
        model = clone(estimator).fit(_rows(X, tr), y[tr])
        rows.append(va)
        window.append(np.full(va.size, k))
        p.append(_positive_proba(model, _rows(X, va)))
    return np.concatenate(rows), np.concatenate(window), np.concatenate(p)


def _logit(P):
    P = np.clip(np.asarray(P, dtype=float), _EPS, 1 - _EPS)
    return np.log(P / (1 - P))


class Average:
    """Mean of the member probabilities. Nothing is learned."""

    needs_fit = False

    def fit(self, P, y):
        self.n_members_ = np.asarray(P).shape[1]
        return self

    def predict_proba(self, P):
        return np.asarray(P, dtype=float).mean(axis=1)

    def params(self) -> dict:
        return {"weights": [1 / self.n_members_] * self.n_members_}


class Stacking:
    """Logistic regression on the member logits, fitted on out-of-fold predictions.

    Logits rather than probabilities: a logistic regression is linear in its
    inputs, and on the logit scale a weighted sum of members is a weighted
    product of their odds, the natural way to pool probability estimates.
    C = 1 on three inputs and 263,000 rows: the penalty is negligible, so the
    weights are close to the unpenalised ones; there is no search over it.
    """

    needs_fit = True

    def __init__(self, C: float = 1.0):
        self.C = C

    def fit(self, P, y):
        self.model_ = LogisticRegression(C=self.C, l1_ratio=0.0, max_iter=1000).fit(_logit(P), np.asarray(y).astype(int))
        return self

    def predict_proba(self, P):
        return self.model_.predict_proba(_logit(P))[:, 1]

    def params(self) -> dict:
        return {"weights": self.model_.coef_[0].tolist(), "intercept": float(self.model_.intercept_[0]), "C": self.C}


def build_combiner(combination: str):
    """Return an unfitted combiner. Justification of the two rules: doc 10, v0.3."""
    if combination == "average":
        return Average()
    if combination == "stacking":
        return Stacking()
    raise ValueError(f"Unknown combination {combination!r}. Choose from {COMBINATIONS}.")


def forward_scores(combination: str, P, y, window, metric: Callable) -> list[float]:
    """Score window k with a combiner fitted on the windows before k only.

    The first window has no earlier window; it is scored only by a combiner
    that learns nothing (average), and skipped for stacking.
    """
    P, y, window = np.asarray(P), np.asarray(y).astype(int), np.asarray(window)
    scores = []
    for k in np.unique(window):
        before, here = window < k, window == k
        combiner = build_combiner(combination)
        if combiner.needs_fit:
            if not before.any():
                continue
            combiner.fit(P[before], y[before])
        else:
            combiner.fit(P[here], y[here])        # learns nothing; records the member count
        scores.append(float(metric(y[here], combiner.predict_proba(P[here]))))
    return scores


def diversity_report(predictions: dict, y=None) -> pd.DataFrame:
    """Pairwise agreement between members, the evidence for (or against) diversity.

    Without labels: Spearman rank correlation of the scores, which is what a
    ranking metric sees. With labels: the Pearson correlation of the errors
    y - p, the quantity that averaging can reduce. Highly correlated errors
    mean the ensemble cannot help, and saying so is better than reporting a
    flat result with no explanation.
    """
    frame = pd.DataFrame({name: np.asarray(p, dtype=float) for name, p in predictions.items()})
    if y is None:
        return frame.corr(method="spearman")
    y = np.asarray(y, dtype=float)
    return frame.rsub(y, axis=0).corr(method="pearson")
