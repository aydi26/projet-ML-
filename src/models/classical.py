"""Standard and advanced algorithms. Owner: Module 3.

AutoML v0.1 uses the standard families named in the guidelines (decision trees,
logistic regression, SVM, linear regression). v0.2 adds the advanced variants
seen in class.

Each builder returns an unfitted Pipeline; hyperparameters are searched by
src/automl/, not hard-coded here.

Every pipeline has the same three steps:

    preprocessor   imputer + (scaler) + one-hot        src/features/preprocessing.py
    decorrelate    drops exact duplicates of a column   fitted on the training rows
    classifier     the model

Choices shared by every family, and why:
  - class_weight=None everywhere. The week-2 baseline does not reweight, and
    reweighting moves the intercept, which distorts the probabilities that
    calibration and the Brier score read (docs/05). Imbalance is handled in the
    metric. Changing it for one family only would break the comparison.
  - "Linear regression" from the guidelines is NOT included: least squares on a
    0/1 target gives scores outside [0, 1], and every model here must output a
    probability for the average-precision ranking and the calibration metrics.
    Logistic regression is the linear model for a binary target.
  - Kernel SVM is NOT included: it scales quadratically or worse in the number
    of rows, which is infeasible on 306,462 training loans. The linear SVM is
    the SVM that fits in the budget.

v0.2 families, and why these two (docs/10 L1.1, L1.2):
  - random_forest: bagging of deep trees. It keeps the non-linearity of a tree
    and averages away the variance that made the single v0.1 tree lose.
  - lightgbm: gradient boosting. It adds trees that correct the errors of the
    previous ones, so it can model the interactions a linear model cannot.
  XGBoost and sklearn's HistGradientBoosting were timed and not kept: they are
  the same boosting mechanism (a second one would be as redundant as the linear
  SVM next to logreg, Spearman 0.995), and LightGBM was the fastest of the three
  (1.8 s per fit on the extended training block, against 5.7 s and 7.5 s).
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED
from src.features.preprocessing import build_preprocessor

# Families of AutoML v0.1, in the order they are reported.
V0_1_MODELS = ["logreg", "decision_tree", "linear_svm"]
# Families of AutoML v0.2.
V0_2_MODELS = ["random_forest", "lightgbm"]


class DropCorrelatedColumns(BaseEstimator, TransformerMixin):
    """Drop columns that are (almost) exact linear copies of an earlier column.

    Placed after the preprocessor, so it sees the encoded matrix and is refitted
    on each training fold: which columns are duplicates is decided from
    training rows only, never from the rows being scored.

    Motivated by measurement, not habit: the approved feature set carries
    fico_range_low, fico_range_high and fico_mean, correlated at r > 0.99999 on
    the training block, which makes the linear design matrix numerically
    singular (docs/05, week-2 report section 2). Columns with zero variance on
    the training rows are dropped too: they carry nothing to learn.

    `threshold` is deliberately strict (|r| >= 0.999): this step removes
    redundancy, not merely correlated-but-informative features.
    """

    def __init__(self, threshold: float = 0.999):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        varying = np.flatnonzero(X.std(axis=0) > 0)
        corr = np.abs(np.corrcoef(X[:, varying], rowvar=False)) if varying.size > 1 else np.ones((1, 1))
        keep: list[int] = []      # positions in `varying`, scanned left to right
        for i in range(varying.size):
            if not any(corr[i, k] >= self.threshold for k in keep):
                keep.append(i)
        keep = varying[keep].tolist()
        self.keep_ = np.array(keep, dtype=int)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} columns, got {X.shape[1]}.")
        return X[:, self.keep_]


# ---------------------------------------------------------------------------
# One constructor per family. `params` come from the search space below.
# ---------------------------------------------------------------------------
def _logreg(random_state: int, C: float = 1.0):
    # L2 only. Measured on the training block (2026-11-26): an L1 fit with
    # liblinear took from 0.2 s to 49 s depending on C, for the same validation
    # AP as L2 (0.2096 at C = 1). Its usual benefit, dropping redundant
    # columns, is already done by `decorrelate`.
    return LogisticRegression(
        C=C, l1_ratio=0.0, solver="liblinear", class_weight=None,
        max_iter=1000, random_state=random_state,
    )


def _decision_tree(random_state: int, max_depth: int = 6, min_samples_leaf: int = 200, criterion: str = "gini"):
    return DecisionTreeClassifier(
        max_depth=max_depth, min_samples_leaf=min_samples_leaf, criterion=criterion,
        class_weight=None, random_state=random_state,
    )


def _linear_svm(random_state: int, C: float = 1.0):
    # LinearSVC outputs a margin, not a probability. A sigmoid (Platt) map turns
    # it into one; it is monotone, so it does not change the ranking. The map is
    # fitted by 3-fold CV inside the training rows the pipeline is given, so it
    # never sees the fold or block being scored. ensemble=False keeps one SVM
    # refitted on all those rows, plus one sigmoid.
    # L2 only, as for logreg: measured, L1 took 30 s per fit against 2 s for L2,
    # for validation AP 0.2088 against 0.2086.
    svm = LinearSVC(C=C, penalty="l2", dual=False, class_weight=None,
                    max_iter=5000, random_state=random_state)
    return CalibratedClassifierCV(svm, method="sigmoid", cv=3, ensemble=False)


def _random_forest(random_state: int, max_features: float = 0.3, min_samples_leaf: int = 200,
                   max_samples: float = 0.3):
    # 300 trees, fixed: more trees never hurt the ranking, they only cost time,
    # so the number of trees is not a hyperparameter to search. Each tree sees a
    # bootstrap sample of `max_samples` of the rows; the seed drives it, so the
    # three seeds now vary the model (docs/10 L1.5). n_jobs=-1: trees are built
    # in parallel. The trees do not depend on the thread count; the averaged
    # probability can differ in the last bit (6e-17) between calls, because
    # threads add the trees in varying order.
    return RandomForestClassifier(
        n_estimators=300, max_features=max_features, min_samples_leaf=min_samples_leaf,
        max_samples=max_samples, bootstrap=True, class_weight=None,
        n_jobs=-1, random_state=random_state,
    )


def _lightgbm(random_state: int, learning_rate: float = 0.05, n_estimators: int = 300,
              num_leaves: int = 31, min_child_samples: int = 200, colsample_bytree: float = 0.8):
    # Imported here so that v0.1 does not need lightgbm installed.
    from lightgbm import LGBMClassifier

    # Row subsampling (80 % per tree, fixed) is what the seed drives.
    # No early stopping: it would need a third, inner temporal split of each
    # fold; the number of trees is searched instead, with the learning rate.
    # deterministic + force_row_wise: same result for the same seed and thread
    # count, which the reproducibility criterion requires.
    return LGBMClassifier(
        learning_rate=learning_rate, n_estimators=n_estimators, num_leaves=num_leaves,
        min_child_samples=min_child_samples, colsample_bytree=colsample_bytree,
        subsample=0.8, subsample_freq=1, class_weight=None,
        deterministic=True, force_row_wise=True, n_jobs=-1, verbose=-1,
        random_state=random_state,
    )


_FAMILIES = {
    # name: (constructor, needs scaling?)
    "logreg": (_logreg, True),           # L1/L2 penalties are not scale-invariant
    "decision_tree": (_decision_tree, False),  # splits are invariant to scaling
    "linear_svm": (_linear_svm, True),   # the margin depends on feature scale
    "random_forest": (_random_forest, False),  # tree-based: scale-invariant
    "lightgbm": (_lightgbm, False),            # tree-based: scale-invariant
}

# Every family receives the same 30 trials; what differs is how many knobs it
# has. The two linear models have one (the regularisation strength C, over six
# decades), so 30 trials cover their space densely; the tree has three. The
# budget is equal in trials and in folds, which is what doc 07 section 2.1
# fixes. Ranges are wide enough that the best value should not sit on a bound.
_SPACES = {
    "logreg": {
        "C": ("float", 1e-4, 1e2, "log"),
    },
    "decision_tree": {
        "max_depth": ("int", 2, 20),
        "min_samples_leaf": ("int", 20, 5_000, "log"),
        "criterion": ("cat", ["gini", "entropy"]),
    },
    "linear_svm": {
        "C": ("float", 1e-4, 1e2, "log"),
    },
    # v0.2: the same 30 trials, over more knobs. The tree ensembles have more
    # capacity settings than a linear model; they get the knobs that control it,
    # no others.
    "random_forest": {
        "max_features": ("float", 0.1, 0.8),
        "min_samples_leaf": ("int", 20, 2_000, "log"),
        "max_samples": ("float", 0.1, 0.5),
    },
    "lightgbm": {
        "learning_rate": ("float", 0.01, 0.2, "log"),
        "n_estimators": ("int", 100, 1_000, "log"),
        "num_leaves": ("int", 8, 256, "log"),
        "min_child_samples": ("int", 20, 2_000, "log"),
        "colsample_bytree": ("float", 0.4, 1.0),
    },
}


def build_model(
    name: str, numeric: list[str], categorical: list[str], y_train=None, *, seed: int = SEED, **params
):
    """Return an unfitted Pipeline for the named algorithm.

    Dispatching through one function keeps the AutoML loop uniform and makes
    the equal-budget rule of doc 07 section 2.1 easy to enforce.

    `y_train` is accepted for signature compatibility with the other builders
    and is not used: no family here derives a setting from the labels.

    `seed` is the random_state of the model, so that a run repeated under three
    seeds varies the model as well as the search (docs/07 section 2.3).
    """
    if name not in _FAMILIES:
        raise ValueError(f"Unknown model {name!r}. Choose from {sorted(_FAMILIES)}.")
    constructor, scale = _FAMILIES[name]
    unknown = set(params) - set(_SPACES[name])
    if unknown:
        raise TypeError(f"{name} does not take {sorted(unknown)}.")
    return Pipeline([
        ("preprocessor", build_preprocessor(list(numeric), list(categorical), scale=scale)),
        ("decorrelate", DropCorrelatedColumns()),
        ("classifier", constructor(seed, **params)),
    ])


def model_builder(name: str, numeric: list[str], categorical: list[str], *, seed: int = SEED):
    """`build(**params)` for the search: the columns fixed, the hyperparameters free."""
    if name not in _FAMILIES:
        raise ValueError(f"Unknown model {name!r}. Choose from {sorted(_FAMILIES)}.")
    return lambda **params: build_model(name, numeric, categorical, seed=seed, **params)


def default_search_space(name: str) -> dict:
    """Hyperparameter search space for the named algorithm.

    Spaces must be comparable in size across families. A wide space for the new
    model and a narrow one for the baseline is an unequal budget wearing a
    disguise.
    """
    if name not in _SPACES:
        raise ValueError(f"Unknown model {name!r}. Choose from {sorted(_SPACES)}.")
    return dict(_SPACES[name])
