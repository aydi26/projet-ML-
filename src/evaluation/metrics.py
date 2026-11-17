"""Metrics. Owner: Module 4.

One shared implementation for every model. Re-implementing a metric per model
is how two numbers end up not comparable.

Metric choice is justified in docs/07_EVALUATION_PROTOCOL.md section 1. The
short version: under imbalance, accuracy rewards predicting the majority, and
ROC-AUC is insensitive to prevalence. Whatever you choose, record the value a
random model would obtain, so "better than chance" is readable.
"""

from __future__ import annotations


def evaluate(y_true, y_prob, *, threshold: float | None = None) -> dict[str, float]:
    """Full metric suite for one model on one split.

    Must include the chance-level value of the primary metric, and the
    prevalence, so the numbers are interpretable without external context.
    """
    raise NotImplementedError("TODO(M4)")


def bootstrap_ci(y_true, y_prob, metric: str, *, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42):
    """Percentile bootstrap interval. Returns (point, lower, upper).

    Criterion 4 rewards reporting uncertainty; a table of point estimates is
    what the rubric calls "purely descriptive".
    """
    raise NotImplementedError("TODO(M4)")


def compare(results_a, results_b, *, metric: str, n_boot: int = 1000):
    """Interval on the DIFFERENCE between two models.

    Two overlapping individual intervals do not imply the difference is
    insignificant, and vice versa. Apply the decision rule written in
    docs/07_EVALUATION_PROTOCOL.md section 2.4 to this interval.
    """
    raise NotImplementedError("TODO(M4)")


def comparison_table(results: dict) -> "object":
    """Stack per-model metrics into the report's comparison table."""
    raise NotImplementedError("TODO(M4)")
