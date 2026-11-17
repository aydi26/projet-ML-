"""Calibration. Owner: Module 4.

A model is calibrated when, among the cases it assigns probability p, a
fraction p really are positive. A model can rank perfectly and still be badly
calibrated - so if the business case in docs/00_PROJECT_CHARTER.md needs a
probability rather than a ranking, this file is where that requirement is
checked.
"""

from __future__ import annotations


def expected_calibration_error(y_true, y_prob, *, n_bins: int = 10) -> float:
    """ECE: population-weighted gap between predicted and observed rates."""
    raise NotImplementedError("TODO(M4)")


def calibration_table(y_true, y_prob, *, n_bins: int = 10):
    """Per-bin predicted vs observed rate. Plot it; do not just cite ECE."""
    raise NotImplementedError("TODO(M4)")


def fit_calibrator(y_prob_valid, y_valid, *, method: str = "isotonic"):
    """Fit a calibration map on VALIDATION.

    Fitting it on test contaminates the final numbers. Monotone methods leave
    the ranking untouched, so AUC is unchanged while Brier and ECE improve -
    demonstrate that rather than asserting it.
    """
    raise NotImplementedError("TODO(M4)")
