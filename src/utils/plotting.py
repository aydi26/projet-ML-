"""Figure helpers. Owner: Module 4.

Every figure referenced by the report is produced here or in notebook 4.2 and
saved to report/figures/ at publication resolution.

Slide 19 of the guidelines lists what to audit on a plot: axis labels, scale,
units, normalisation. A figure without units is not finished.
"""

from __future__ import annotations

from pathlib import Path


def save_figure(fig, name: str, *, dpi: int = 150) -> Path:
    """Save to report/figures/<name>.png, creating the folder if needed."""
    raise NotImplementedError("TODO(M4)")


def plot_missingness(df, *, top: int = 30):
    """Horizontal bar chart of the most-missing columns. Doc 02 section 2.1."""
    raise NotImplementedError("TODO(M1)")


def plot_class_balance(y):
    """Class distribution, annotated with the majority-class accuracy."""
    raise NotImplementedError("TODO(M1)")


def plot_target_over_time(df, time_column: str, target: str):
    """Target rate per period.

    If this drifts, it is the evidence that justifies an out-of-time split
    (doc 04 section 2.1). Produce it before choosing the split, not after.
    """
    raise NotImplementedError("TODO(M1)")


def plot_reliability(y_true, y_prob, *, n_bins: int = 10, label: str = ""):
    """Reliability diagram: mean predicted probability vs observed rate."""
    raise NotImplementedError("TODO(M4)")
