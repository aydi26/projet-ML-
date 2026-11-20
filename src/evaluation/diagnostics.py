"""Diagnostics and failure-mode analysis. Owner: Module 4.

Implements docs/07_EVALUATION_PROTOCOL.md section 4. The rubric asks you to
"analyze and critique your results", which needs more than one aggregate number
per model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Thresholds for the automatic reading below. They are deliberately explicit
# rather than hidden in the code: they are a judgement call, and the defense
# question "why 0.05?" has to have an answer. Override per project in
# docs/04_LEARNING_TESTING_PLAN.md section 3.
OVERFIT_GAP = 0.05       # train exceeds validation by more than this
UNDERFIT_MARGIN = 0.02   # validation barely exceeds the chance level


def fit_gap(
    train_metrics: dict,
    valid_metrics: dict,
    *,
    metric: str = "pr_auc",
    chance_key: str = "pr_auc_chance",
) -> dict:
    """Train vs validation gap, with a reading: overfit, underfit, or healthy.

    The reading is a heuristic, not a verdict — it exists so that the diagnosis
    is stated explicitly instead of being left implicit in a pair of numbers.
    Underfitting is the one teams forget: a model close to chance on BOTH sets
    has not overfitted, it has learned nothing, and the response is the opposite
    (more capacity, better features) to the response for overfitting.
    """
    train = float(train_metrics[metric])
    valid = float(valid_metrics[metric])
    chance = float(valid_metrics.get(chance_key, 0.0))
    gap = train - valid
    lift = valid - chance

    if lift <= UNDERFIT_MARGIN:
        reading = "underfitting — validation is at chance level, regardless of the gap"
    elif gap > OVERFIT_GAP:
        reading = "overfitting — the model memorises the training fold"
    elif gap < -OVERFIT_GAP:
        reading = (
            "validation beats training — suspect a leak in the validation path, "
            "or a split where the two periods are not comparable"
        )
    else:
        reading = "healthy — gap within tolerance and clearly above chance"

    return {
        "metric": metric,
        "train": train,
        "valid": valid,
        "gap": gap,
        "chance": chance,
        "lift_over_chance": lift,
        "reading": reading,
    }


def learning_curve(estimator, X, y, *, cv, sizes):
    """Performance vs training-set size. Answers: would more data help?"""
    raise NotImplementedError("TODO(M4)")


def validation_curve(estimator, X, y, *, param_name, param_range, cv):
    """Performance vs one hyperparameter. Answers: is capacity the bottleneck?"""
    raise NotImplementedError("TODO(M4)")


def slice_performance(
    y_true,
    y_prob,
    slices,
    *,
    min_size: int = 50,
) -> pd.DataFrame:
    """Metric per segment of the data.

    Parameters
    ----------
    slices
        A Series (or array) of the same length as `y_true` giving each row's
        segment, e.g. the origination period, a risk grade, or a category.

    A failure shared by every model points at the data or the problem; a
    failure specific to one model points at that model. That distinction is the
    critical analysis the rubric rewards.

    `n` and `n_positive` are returned alongside the scores because a slice with
    12 rows or with zero positives produces a number that looks like a finding
    and is not. Slices below `min_size` are flagged rather than dropped, so
    nothing disappears silently.
    """
    from .metrics import evaluate

    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    slices = pd.Series(np.asarray(slices).ravel(), name="slice")

    if not (len(y_true) == len(y_prob) == len(slices)):
        raise ValueError(
            f"length mismatch: y_true={len(y_true)}, y_prob={len(y_prob)}, "
            f"slices={len(slices)}"
        )

    rows = []
    for value, idx in slices.groupby(slices, sort=True).groups.items():
        positions = slices.index.get_indexer(idx)
        yt, yp = y_true[positions], y_prob[positions]
        n_pos = int(yt.sum())

        row: dict[str, object] = {
            "slice": value,
            "n": int(yt.size),
            "n_positive": n_pos,
            "reliable": bool(yt.size >= min_size and 0 < n_pos < yt.size),
        }
        if 0 < n_pos < yt.size:
            scores = evaluate(yt, yp)
            row.update(
                {k: scores[k] for k in ("pr_auc", "pr_auc_chance", "roc_auc", "brier")}
            )
        else:
            # A slice with a single class has no defined ranking metric. Say so
            # rather than emitting a NaN the reader has to interpret.
            row.update(
                {
                    "pr_auc": np.nan,
                    "pr_auc_chance": float(yt.mean()) if yt.size else np.nan,
                    "roc_auc": np.nan,
                    "brier": np.nan,
                }
            )
        rows.append(row)

    return pd.DataFrame(rows).sort_values("slice").reset_index(drop=True)


def perturbation_test(model, X, y, *, perturbation: str, magnitude: float):
    """Re-score under a controlled perturbation of the inputs.

    Criterion 6 asks you to predict pipeline behaviour under covariate shift,
    outliers and violated assumptions. Measuring the degradation beforehand
    beats guessing at the defense. Record results in
    docs/08_RISK_REGISTER.md section 2.1.
    """
    raise NotImplementedError("TODO(M4)")
