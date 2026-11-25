# P-1 transcript excerpts: feature engineering and leakage prevention

**Status:** excerpts only. The full earlier assistant/user exchange was not
retained in this repository. Do not present this file as a verbatim full
transcript; O should append the original exchange if available before final
submission.

## User request excerpt

> fix the notebook you know already my tasks

## Follow-up constraints present in the project materials

- Only use reviewed fields available at or before loan origination.
- Fit learned preprocessing on training folds only.
- Keep timing-unverified fields out of model features until O verifies them.
- Distinguish row-wise feature engineering from fitted preprocessing.

## Observed verification

- The preprocessing notebook checked whole-frame versus batched engineering.
- It checked that the preprocessor remained unfitted before training.
- It checked that an unseen later-only category transformed without error.
- The cohort's mixed-ID failure was fixed with an explicit string dtype and a
  regression test.

These notes summarize the surviving task record; they are not a substitute for
the original full prompt transcript or O's human review.
