"""AutoML v0.1 - Standard AutoML. Step 2.5. Owner: M3.

    First version. Scope per the guidelines: data preparation, feature
    engineering, model selection across standard algorithms, hyperparameter
    optimisation.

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
    raise NotImplementedError("TODO(M3)")
