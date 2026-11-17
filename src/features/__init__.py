"""Module 1 - feature engineering and preprocessing.

The split that matters, per docs/03_PREPROCESSING_RATIONALE.md section 2:

    engineering.py   row-wise transforms. Depend on one row only.
                     Safe to apply before splitting.

    preprocessing.py fitted transforms. Estimate a statistic across rows.
                     NEVER applied before splitting.
"""
