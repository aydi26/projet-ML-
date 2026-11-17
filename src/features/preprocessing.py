"""Fitted preprocessing. Owner: Module 1.

CONTRACT: `build_preprocessor` returns an **unfitted** transformer. It must be
placed inside an sklearn Pipeline so that imputers, scalers and encoders are
re-fitted on the training fold only, inside every CV split.

There must be no `fit_transform` on a full, unsplit frame anywhere in this
repository. The brief caps the technical grade at 10/20 for exactly that.
"""

from __future__ import annotations


def build_preprocessor(numeric: list[str], categorical: list[str], *, scale: bool = True):
    """Return an UNFITTED ColumnTransformer.

    Implements the specification table of
    docs/03_PREPROCESSING_RATIONALE.md section 7.

    `scale` is per model family, not a global setting: linear models and neural
    networks need it, tree ensembles do not.

    Categorical encoding must tolerate categories unseen during fitting -
    otherwise the out-of-time test either crashes or, worse, is quietly used to
    build the vocabulary.
    """
    raise NotImplementedError("TODO(M1)")


def build_resampling_pipeline(numeric: list[str], categorical: list[str], strategy: str):
    """Preprocessor + resampler, as an imblearn Pipeline.

    Resampling MUST sit inside the pipeline so it applies to the training fold
    only and never to the fold being scored. Synthetic rows interpolated from
    validation neighbours are leakage.

    Before using this, check docs/03_PREPROCESSING_RATIONALE.md section 6:
    class weighting changes no row and usually performs comparably.
    """
    raise NotImplementedError("TODO(M1)")


def make_xy(df, numeric: list[str], categorical: list[str]):
    """Return (X, y) with the leakage guard applied one last time."""
    raise NotImplementedError("TODO(M1)")
