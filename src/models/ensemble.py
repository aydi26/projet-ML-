"""Ensemble learning. Owner: Module 3.

Step 3.5 - "Combine several algorithms for ensemble learning decision making".
Design recorded in docs/10_LIMITATIONS_LOG.md, version 0.3.

Two things to get right:

1. **Diversity.** An ensemble of near-identical models adds nothing. Justify
   why your base learners make different errors.

2. **Meta-features must be out-of-sample.** The meta-learner has to be trained
   on predictions the base learners did not fit on. With a time axis this is
   delicate: forward-chaining folds are not a partition of the data, and some
   sklearn meta-estimators require a partition. Check before you build, and if
   you hit that wall, document it - it is a legitimate AI_AUDIT entry.
"""

from __future__ import annotations


def build_ensemble(
    numeric: list[str],
    categorical: list[str],
    base_models: list[str],
    *,
    combination: str = "stacking",
    y_train=None,
):
    """Return an unfitted ensemble Pipeline.

    `combination` is one of voting / averaging / stacking / blending.
    Justify the choice in doc 10, v0.3.
    """
    raise NotImplementedError("TODO(M3)")


def diversity_report(predictions: dict):
    """Pairwise agreement and error correlation between base learners.

    Evidence for the diversity claim. Highly correlated errors mean the
    ensemble cannot help, and saying so is better than reporting a flat result
    with no explanation.
    """
    raise NotImplementedError("TODO(M3)")
