"""Calibration. Owner: Module 4 (A).

A model is calibrated when, among the cases it assigns probability p, a
fraction p really are positive. A model can rank perfectly and still be badly
calibrated — so if the business case in docs/00_PROJECT_CHARTER.md needs a
probability rather than a ranking, this file is where that requirement is
checked.

Reference for temperature scaling and the over-confidence of modern networks:
Guo, Pleiss, Sun & Weinberger (2017), "On Calibration of Modern Neural
Networks", ICML.

Like metrics.py, nothing here depends on the dataset — these are pure functions
of (y_true, y_prob).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Probabilities are clipped away from 0 and 1 before any logit, which would
# otherwise be infinite.
_EPS = 1e-12


def _as_arrays(y_true, y_prob) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if y_true.shape != y_prob.shape:
        raise ValueError(
            f"shape mismatch: y_true {y_true.shape} vs y_prob {y_prob.shape}"
        )
    return y_true, y_prob


def _bin_index(y_prob: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-width bin assignment on [0, 1], with 1.0 falling in the last bin."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    return np.digitize(y_prob, edges[1:-1], right=False)


def expected_calibration_error(y_true, y_prob, *, n_bins: int = 10) -> float:
    """ECE: population-weighted gap between predicted and observed rates.

    0 is perfect calibration. Equal-width bins, as in Guo et al. (2017).

    Caveat worth knowing before quoting a number: ECE depends on `n_bins`, and
    with few samples per bin the observed rate is itself noisy, which biases ECE
    upward. Report the bin count alongside the value, and prefer the reliability
    diagram — a single scalar hides *where* the model is over-confident.
    """
    y_true, y_prob = _as_arrays(y_true, y_prob)
    if y_true.size == 0:
        raise ValueError("empty input: nothing to measure")

    idx = _bin_index(y_prob, n_bins)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if not mask.any():
            continue
        ece += mask.mean() * abs(y_prob[mask].mean() - y_true[mask].mean())
    return float(ece)


def calibration_table(y_true, y_prob, *, n_bins: int = 10) -> pd.DataFrame:
    """Per-bin predicted vs observed rate. Plot this; do not just cite ECE.

    `n` matters when reading the table: a large gap in a bin holding 12 rows is
    noise, not miscalibration.
    """
    y_true, y_prob = _as_arrays(y_true, y_prob)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = _bin_index(y_prob, n_bins)

    rows = []
    for b in range(n_bins):
        mask = idx == b
        rows.append(
            {
                "bin": f"[{edges[b]:.2f}, {edges[b + 1]:.2f})",
                "n": int(mask.sum()),
                "mean_predicted": float(y_prob[mask].mean()) if mask.any() else np.nan,
                "observed_rate": float(y_true[mask].mean()) if mask.any() else np.nan,
                "gap": float(y_prob[mask].mean() - y_true[mask].mean())
                if mask.any()
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Calibrators
#
# All three are monotone, so none of them reorders the predictions. The
# distinction that matters:
#
#   sigmoid / temperature : STRICTLY monotone -> ranking exactly preserved,
#                           so ROC-AUC and PR-AUC are unchanged to float
#                           precision.
#   isotonic              : WEAKLY monotone -> maps distinct scores onto shared
#                           plateaus, creating ties. Ties change AUC slightly
#                           (they count as half a concordant pair). Isotonic is
#                           more flexible and usually calibrates better, but
#                           "AUC is unchanged" is then only approximately true.
#
# Fit on VALIDATION, never on test: the calibrator is a model-selection
# decision, and fitting it on test contaminates every number reported after.
# ---------------------------------------------------------------------------
def fit_calibrator(y_prob_valid, y_valid, *, method: str = "sigmoid"):
    # The default is sigmoid, matching `models.baseline.calibrate` and
    # docs/05. It used to be isotonic, which is a trap in two ways: it can
    # create ties and so perturbs the ranking the primary metric measures, and
    # its in-sample equal-width-bin ECE is exactly 0.000 by construction - a
    # number that reads as "perfectly calibrated" and means nothing. Pass
    # method="isotonic" deliberately, and only score it on held-out rows.
    """Fit a calibration map on validation. Returns a callable p -> p_calibrated.

    Parameters
    ----------
    method
        ``"isotonic"``    non-parametric, flexible, needs more data, introduces ties.
        ``"sigmoid"``     Platt scaling: a 2-parameter logistic on the logit.
                          Strictly monotone, robust on small validation sets.
        ``"temperature"`` single parameter dividing the logit (Guo et al. 2017).
                          Strictly monotone, cannot fix a shape error — only
                          over- or under-confidence.
    """
    y_valid, y_prob_valid = _as_arrays(y_valid, y_prob_valid)

    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression

        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(y_prob_valid, y_valid)
        return lambda p: np.clip(iso.predict(np.asarray(p, dtype=float).ravel()), 0.0, 1.0)

    if method == "sigmoid":
        from sklearn.linear_model import LogisticRegression

        z = _logit(y_prob_valid).reshape(-1, 1)
        lr = LogisticRegression(C=1e10, solver="lbfgs").fit(z, y_valid.astype(int))
        return lambda p: lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]

    if method == "temperature":
        t = fit_temperature(_logit(y_prob_valid), y_valid)
        return lambda p: _sigmoid(_logit(p) / t)

    raise ValueError(
        f"Unknown method {method!r}. Choose 'isotonic', 'sigmoid' or 'temperature'."
    )


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float).ravel(), _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def _sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def fit_temperature(logits_valid, y_valid, *, max_iter: int = 200) -> float:
    """Fit a single temperature T on VALIDATION logits (Guo et al., 2017).

    Divide logits by T before the sigmoid. T > 1 means the model was
    over-confident, which is the usual direction for a neural network.

    Implemented with a plain scalar line search rather than an optimiser so the
    whole function stays explainable at the defense: the objective is convex in
    log T, so a coarse-then-fine grid is both sufficient and transparent.
    """
    logits = np.asarray(logits_valid, dtype=float).ravel()
    y = np.asarray(y_valid, dtype=float).ravel()

    def nll(t: float) -> float:
        """Binary cross-entropy of the temperature-scaled logits.

        `logaddexp(0, z) - y*z` is the numerically stable form of
        `-[y*log(sigmoid(z)) + (1-y)*log(1-sigmoid(z))]`; writing it with an
        explicit sigmoid overflows for |z| around 700.
        """
        z = logits / t
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    best_t, best_nll = 1.0, nll(1.0)
    grid = np.linspace(0.05, 10.0, 200)
    for t in grid:
        v = nll(float(t))
        if v < best_nll:
            best_t, best_nll = float(t), v

    # Refine around the coarse optimum.
    lo, hi = max(0.01, best_t - 0.05), best_t + 0.05
    for t in np.linspace(lo, hi, 200):
        v = nll(float(t))
        if v < best_nll:
            best_t, best_nll = float(t), v

    return best_t
