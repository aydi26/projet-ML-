"""Metrics. Owner: Module 4 (A).

One shared implementation for every model. Re-implementing a metric per model
is how two numbers end up not comparable.

Metric choice is justified in docs/07_EVALUATION_PROTOCOL.md section 1. The
short version: under imbalance, accuracy rewards predicting the majority, and
ROC-AUC is insensitive to prevalence. Whatever you choose, record the value a
random model would obtain, so "better than chance" is readable.

Nothing in this file depends on the dataset, the cohort or the split — these
are pure functions of (y_true, y_prob). That is why module 4 can implement and
test them before the upstream pipeline exists.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .calibration import expected_calibration_error

DEFAULT_THRESHOLD = 0.5


def _as_arrays(y_true, y_prob) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if y_true.shape != y_prob.shape:
        raise ValueError(
            f"y_true has shape {y_true.shape} but y_prob has {y_prob.shape}. "
            "A common cause is passing predict_proba(X) instead of its [:, 1] column."
        )
    if y_prob.size and (y_prob.min() < 0 or y_prob.max() > 1):
        raise ValueError(
            "y_prob must contain probabilities in [0, 1], not decision scores or "
            "logits. Apply a sigmoid first, or use predict_proba."
        )
    return y_true, y_prob


def evaluate(
    y_true, y_prob, *, threshold: float | None = None, n_bins: int = 10
) -> dict[str, float]:
    """Full metric suite for one model on one split.

    Reports the chance-level value of the ranking metrics and the prevalence, so
    the numbers are interpretable without external context: PR-AUC of 0.30 means
    nothing until you know whether a random model scores 0.05 or 0.28.

    `threshold` only affects the hard-decision metrics (accuracy, precision,
    recall, F1). It defaults to 0.5, which is a convention, **not** a decision:
    the operating threshold must be derived from the error costs in
    docs/00_PROJECT_CHARTER.md section 2.2 and selected on validation.
    """
    y_true, y_prob = _as_arrays(y_true, y_prob)
    if y_true.size == 0:
        raise ValueError("empty input: nothing to evaluate")

    thr = DEFAULT_THRESHOLD if threshold is None else float(threshold)
    prevalence = float(y_true.mean())
    y_pred = (y_prob >= thr).astype(int)

    single_class = len(np.unique(y_true)) < 2

    return {
        # --- ranking, prevalence-sensitive: the headline under imbalance ----
        "pr_auc": float("nan") if single_class else float(
            average_precision_score(y_true, y_prob)
        ),
        "pr_auc_chance": prevalence,  # a random model's average precision
        # --- ranking, prevalence-insensitive: reported, never the headline --
        "roc_auc": float("nan") if single_class else float(
            roc_auc_score(y_true, y_prob)
        ),
        "roc_auc_chance": 0.5,
        # --- probability quality: what matters if you need a probability ----
        "brier": float(brier_score_loss(y_true, y_prob)),
        "brier_chance": prevalence * (1 - prevalence),  # predicting the base rate
        "ece": expected_calibration_error(y_true, y_prob, n_bins=n_bins),
        # --- hard decisions at `threshold` ----------------------------------
        "accuracy": float((y_pred == y_true).mean()),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": thr,
        # --- context ---------------------------------------------------------
        "prevalence": prevalence,
        "accuracy_majority": max(prevalence, 1 - prevalence),
        "n": int(y_true.size),
        "n_positive": int(y_true.sum()),
    }


# ---------------------------------------------------------------------------
# Uncertainty
# ---------------------------------------------------------------------------
_METRIC_FNS = {
    "pr_auc": average_precision_score,
    "roc_auc": roc_auc_score,
    "brier": brier_score_loss,
    "ece": lambda yt, yp: expected_calibration_error(yt, yp),
}

# Metrics where a LOWER value is better. Used by `compare` to orient the sign.
LOWER_IS_BETTER = {"brier", "ece"}


def _metric_fn(metric: str):
    if metric not in _METRIC_FNS:
        raise ValueError(f"Unknown metric {metric!r}. Choose from {sorted(_METRIC_FNS)}.")
    return _METRIC_FNS[metric]


def _boot_indices(n: int, y_true: np.ndarray, rng, max_tries: int = 100) -> np.ndarray:
    """Resample indices, retrying until both classes are present.

    A resample containing a single class makes AUC undefined. Retrying rather
    than dropping keeps the number of bootstrap replicates honest, but it can
    loop forever on an extremely rare positive class — hence the cap.
    """
    for _ in range(max_tries):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) >= 2:
            return idx
    raise RuntimeError(
        "Could not draw a bootstrap resample containing both classes after "
        f"{max_tries} tries. The positive class is too rare for a bootstrap at "
        "this sample size; report the point estimate and say so."
    )


def _resampler(metric: str, y_true: np.ndarray, y_prob: np.ndarray):
    """Return `f(idx)`: the metric on the bootstrap resample given by `idx`.

    For average precision there is an exact fast path (added by Module 3,
    2026-11-26). A resample is the same rows drawn with multiplicity, i.e. the
    original rows with integer weights `bincount(idx)`. Average precision only
    depends on the ranking and on cumulative positive and negative counts at
    each distinct score, so the rows can be sorted ONCE and every replicate
    reduced to weighted cumulative sums: about 3.5 ms instead of 29 ms on the
    120,790 validation rows, and equal to sklearn's value to 1e-16 (ties
    included; `tests/test_metrics.py` checks it). The other metrics keep the
    direct call.
    """
    fn = _metric_fn(metric)
    if metric != "pr_auc":
        return lambda idx: float(fn(y_true[idx], y_prob[idx]))

    n = y_true.size
    order = np.argsort(-y_prob, kind="mergesort")
    scores = y_prob[order]
    last_of_tie_group = np.r_[np.flatnonzero(np.diff(scores)), n - 1]
    y_sorted = y_true[order].astype(float)

    def average_precision(idx: np.ndarray) -> float:
        weights = np.bincount(idx, minlength=n)[order].astype(float)
        tp = np.cumsum(weights * y_sorted)[last_of_tie_group]
        fp = np.cumsum(weights * (1.0 - y_sorted))[last_of_tie_group]
        drawn = tp + fp
        # A tie group can be absent from the resample (all weights 0); its
        # recall step is then 0 too, so its precision is set to 0, not 0/0.
        precision = np.divide(tp, drawn, out=np.zeros_like(tp), where=drawn > 0)
        recall_step = np.diff(np.r_[0.0, tp]) / tp[-1]
        return float(np.sum(recall_step * precision))

    return average_precision


def bootstrap_ci(
    y_true,
    y_prob,
    metric: str = "pr_auc",
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Percentile bootstrap interval. Returns (point, lower, upper).

    Resamples the evaluation rows with replacement, so this quantifies
    **sampling** variance — how much the score would move on a different test
    set of the same size. It does NOT capture training variance; for that,
    re-train under several seeds. The two answer different questions and
    docs/07_EVALUATION_PROTOCOL.md section 2.3 asks you to say which you report.

    Criterion 4 rewards reporting uncertainty; a table of point estimates is
    what the rubric calls "purely descriptive".
    """
    y_true, y_prob = _as_arrays(y_true, y_prob)
    fn = _metric_fn(metric)
    rng = np.random.default_rng(seed)
    n = y_true.size

    point = float(fn(y_true, y_prob))
    on_resample = _resampler(metric, y_true, y_prob)
    draws = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = _boot_indices(n, y_true, rng)
        draws[i] = on_resample(idx)

    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def compare(
    y_true,
    y_prob_a,
    y_prob_b,
    *,
    metric: str = "pr_auc",
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float | bool]:
    """Confidence interval on the DIFFERENCE between two models (A minus B).

    NOTE: the signature differs from the original stub, which took two metric
    dicts. A paired bootstrap needs the raw predictions, not the aggregated
    scores — both models are scored on the *same* rows, and resampling them
    jointly cancels the shared test-set noise. Comparing two independent
    intervals instead throws that cancellation away and is less sensitive.

    Why this and not two separate intervals: overlapping individual intervals do
    NOT imply the difference is insignificant, and non-overlapping ones are not
    required for it to be. Only the interval on the difference answers the
    question. Apply the decision rule from
    docs/07_EVALUATION_PROTOCOL.md section 2.4 to `excludes_zero`.
    """
    y_true, y_prob_a = _as_arrays(y_true, y_prob_a)
    _, y_prob_b = _as_arrays(y_true, y_prob_b)
    fn = _metric_fn(metric)
    rng = np.random.default_rng(seed)
    n = y_true.size

    sign = -1.0 if metric in LOWER_IS_BETTER else 1.0
    point = sign * (float(fn(y_true, y_prob_a)) - float(fn(y_true, y_prob_b)))

    on_resample_a = _resampler(metric, y_true, y_prob_a)
    on_resample_b = _resampler(metric, y_true, y_prob_b)
    draws = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = _boot_indices(n, y_true, rng)  # SAME rows for both models
        draws[i] = sign * (on_resample_a(idx) - on_resample_b(idx))

    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {
        "metric": metric,
        "difference": point,            # positive => A is better than B
        "lower": float(lo),
        "upper": float(hi),
        "excludes_zero": bool(lo > 0 or hi < 0),
        "n_boot": n_boot,
    }


def comparison_table(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Stack per-model metric dicts into the report's comparison table.

    Sorted by PR-AUC descending when available. Remember that the ordering is
    not the conclusion: use `compare` before claiming one model beats another.
    """
    if not results:
        raise ValueError("no results to tabulate")
    table = pd.DataFrame(results).T.rename_axis("model").reset_index()
    if "pr_auc" in table.columns:
        table = table.sort_values("pr_auc", ascending=False, na_position="last")
    return table.reset_index(drop=True)
