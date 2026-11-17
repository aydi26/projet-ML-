"""AutoML v0.4 - Out-of-course algorithm. Step 3.6-3.8. Owner: M4.

    Limitation of v0.3 that motivated this version:
    TODO(M4) - cite the L3.x entry from docs/10_LIMITATIONS_LOG.md.

Results and the limitations THIS version introduces go in
docs/10_LIMITATIONS_LOG.md. No new version without a documented limitation of
the previous one.
"""

from __future__ import annotations


def run(X_train, y_train, X_valid, y_valid, *, cv, n_trials: int, seed: int):
    """Run this version end to end and return its metrics.

    Must write a config to experiments/configs/ and metrics to
    experiments/results/ so the numbers in the report are traceable.
    """
    raise NotImplementedError("TODO(M4)")
