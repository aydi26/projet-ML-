"""Out-of-course algorithm (v0.4). Owner: Module 4.

Step 3.6-3.8. Algorithm, reference paper and hyperparameter justification:
docs/11_ALGORITHM_CARD_DL.md.

Criterion 5 grades whether you can explain "every function, hyperparameter, and
library call" in your own module. A readable implementation you understand
beats an opaque one-line call to a package.

Leakage risks specific to this module (doc 11 section 5.1):
  - early stopping must read the VALIDATION set, never test;
  - normalisation statistics fitted on the training fold only;
  - encoder vocabulary built on train only, unseen categories bucketed.
"""

from __future__ import annotations


def build_model(**hyperparameters):
    """Construct the model. Every hyperparameter documented in doc 11 section 3.4."""
    raise NotImplementedError("TODO(M4)")


def train(
    X_train,
    y_train,
    X_valid,
    y_valid,
    *,
    max_epochs: int,
    patience: int,
    seed: int,
    **hyperparameters,
):
    """Fit with early stopping on the VALIDATION split.

    The guard rail of this module: `X_valid` must be the validation split, never
    the test split. Choosing the stopping epoch on test data is leakage through
    the model-selection channel - it raises no error, survives code review, and
    inflates every number reported afterwards.

    Returns (model, history) where history is one record per epoch.
    """
    raise NotImplementedError("TODO(M4)")


def predict_proba(model, X, *, batch_size: int = 4096):
    """Predicted probabilities for the positive class."""
    raise NotImplementedError("TODO(M4)")
