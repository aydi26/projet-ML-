"""Model builders.

Every builder returns an UNFITTED sklearn Pipeline whose first step is the
preprocessor. That is the structural guarantee against preprocessing leakage:
`.fit()` and `cross_val_score` both re-fit the transformers per fold.
"""
