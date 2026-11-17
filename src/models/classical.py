"""Standard and advanced algorithms. Owner: Module 3.

AutoML v0.1 uses the standard families named in the guidelines (decision trees,
logistic regression, SVM, linear regression). v0.2 adds the advanced variants
seen in class.

Each builder returns an unfitted Pipeline; hyperparameters are searched by
src/automl/, not hard-coded here.
"""

from __future__ import annotations


def build_model(name: str, numeric: list[str], categorical: list[str], y_train=None, **params):
    """Return an unfitted Pipeline for the named algorithm.

    Dispatching through one function keeps the AutoML loop uniform and makes
    the equal-budget rule of doc 07 section 2.1 easy to enforce.

    Raise a clear error for an unknown name rather than silently defaulting.
    """
    raise NotImplementedError("TODO(M3)")


def default_search_space(name: str) -> dict:
    """Hyperparameter search space for the named algorithm.

    Spaces must be comparable in size across families. A wide space for the new
    model and a narrow one for the baseline is an unequal budget wearing a
    disguise.
    """
    raise NotImplementedError("TODO(M3)")
