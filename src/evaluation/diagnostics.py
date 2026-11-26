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


def learning_curve(estimator, X, y, *, cv, sizes, metric: str = "pr_auc") -> pd.DataFrame:
    """Performance vs training-set size. Answers: would more data help?

    The rows kept at each size are the LAST ones of the fold's training window,
    not a random sample: the folds here are forward-chained, so "half the data"
    has to mean "the most recent half" rather than a draw spread over the whole
    history. A random subsample would quietly answer a different question -
    what happens with sparser history - and would flatter the curve.

    A curve still rising at the full size says more vintages would help. A flat
    one says the ceiling is the features or the model, which is the reading
    that matters for a project that cannot collect more data.
    """
    from sklearn.base import clone

    from .metrics import _metric_fn

    score = _metric_fn(metric)
    y = np.asarray(y).astype(int)
    rows = []
    for size in sizes:
        if not 0 < size <= 1:
            raise ValueError(f"sizes must be fractions in (0, 1]; got {size}.")
        fold_scores, used = [], []
        for train_idx, valid_idx in cv:
            keep = max(1, int(round(len(train_idx) * size)))
            subset = np.asarray(train_idx)[-keep:]          # the most recent rows
            if len(np.unique(y[subset])) < 2:
                continue
            fitted = clone(estimator).fit(_rows(X, subset), y[subset])
            fold_scores.append(float(score(y[valid_idx], _proba(fitted, _rows(X, valid_idx)))))
            used.append(keep)
        if not fold_scores:
            continue
        rows.append({
            "size_fraction": float(size),
            "n_train_mean": float(np.mean(used)),
            "score_mean": float(np.mean(fold_scores)),
            "score_std": float(np.std(fold_scores)),
            "n_folds": len(fold_scores),
        })
    return pd.DataFrame(rows)


def validation_curve(
    estimator, X, y, *, param_name, param_range, cv, metric: str = "pr_auc"
) -> pd.DataFrame:
    """Performance vs one hyperparameter. Answers: is capacity the bottleneck?

    Both the training-fold and the validation-fold score are returned, because
    the shape of the pair is the diagnosis: the two rising together means the
    model is still underfitted, train rising while validation falls is the
    classic overfitting elbow, and both flat means this knob is not what is
    holding the model back - look elsewhere before tuning it further.
    """
    from sklearn.base import clone

    from .metrics import _metric_fn

    score = _metric_fn(metric)
    y = np.asarray(y).astype(int)
    rows = []
    for value in param_range:
        train_scores, valid_scores = [], []
        for train_idx, valid_idx in cv:
            fitted = clone(estimator).set_params(**{param_name: value}).fit(
                _rows(X, train_idx), y[train_idx]
            )
            train_scores.append(float(score(y[train_idx], _proba(fitted, _rows(X, train_idx)))))
            valid_scores.append(float(score(y[valid_idx], _proba(fitted, _rows(X, valid_idx)))))
        rows.append({
            param_name: value,
            "train_mean": float(np.mean(train_scores)),
            "valid_mean": float(np.mean(valid_scores)),
            "valid_std": float(np.std(valid_scores)),
            "gap": float(np.mean(train_scores) - np.mean(valid_scores)),
        })
    return pd.DataFrame(rows)


def _rows(X, idx):
    return X.iloc[idx] if hasattr(X, "iloc") else X[idx]


def _proba(estimator, X) -> np.ndarray:
    """Positive-class probability, whatever the estimator calls its classes."""
    classes = list(getattr(estimator, "classes_", [0, 1]))
    return np.asarray(estimator.predict_proba(X))[:, classes.index(1)]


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

    `model` is anything with a `predict_proba`, or a plain callable returning
    the positive-class probability - the v0.4 scorer is the latter.

    Perturbations, all applied to the numeric columns only, because shifting a
    category means inventing a level the encoder has never seen and that is a
    different experiment:

    ``"shift"``   add `magnitude` x the column's standard deviation to every
                  row. This is covariate shift in its plainest form: incomes
                  drift upward, the model is not retrained.
    ``"noise"``   add Gaussian noise of that standard deviation. Measurement
                  error rather than drift.
    ``"missing"`` blank `magnitude` of the values at random, so the pipeline's
                  imputer has to carry them. Answers what a degraded feed costs.

    Both average precision and the Brier score are reported, and the pair is
    the point. A uniform ``"shift"`` moves every score of a linear model by the
    same amount on the logit scale, so the RANKING is untouched and average
    precision does not move at all - while the probabilities, and therefore the
    Brier score, degrade badly. Reporting only a ranking metric would make
    covariate shift look harmless, which is precisely the mistake this test
    exists to prevent.
    """
    from .metrics import _metric_fn

    if not 0 <= magnitude:
        raise ValueError("magnitude must be non-negative.")
    if perturbation not in {"shift", "noise", "missing"}:
        raise ValueError(
            f"Unknown perturbation {perturbation!r}; choose shift, noise or missing."
        )
    if not hasattr(X, "copy"):
        raise TypeError("perturbation_test needs a DataFrame to know which columns are numeric.")

    score = _metric_fn("pr_auc")
    y = np.asarray(y).astype(int)
    predict = model if callable(model) and not hasattr(model, "predict_proba") else (
        lambda frame: _proba(model, frame)
    )

    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    if not numeric:
        raise ValueError("No numeric column to perturb.")

    rng = np.random.default_rng(0)
    perturbed = X.copy()
    for column in numeric:
        values = perturbed[column].astype(float)
        if perturbation == "shift":
            perturbed[column] = values + magnitude * values.std()
        elif perturbation == "noise":
            perturbed[column] = values + rng.normal(0, magnitude * values.std(), len(values))
        else:
            mask = rng.random(len(values)) < magnitude
            perturbed.loc[mask, column] = np.nan

    from sklearn.metrics import brier_score_loss

    p_before, p_after = predict(X), predict(perturbed)
    before, after = float(score(y, p_before)), float(score(y, p_after))
    brier_before = float(brier_score_loss(y, p_before))
    brier_after = float(brier_score_loss(y, p_after))
    return {
        "perturbation": perturbation,
        "magnitude": float(magnitude),
        "n_columns_perturbed": len(numeric),
        "pr_auc_before": before,
        "pr_auc_after": after,
        "drop": before - after,
        "relative_drop": (before - after) / before if before else float("nan"),
        "brier_before": brier_before,
        "brier_after": brier_after,
        "brier_increase": brier_after - brier_before,
    }
