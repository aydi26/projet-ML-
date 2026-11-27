# Hand-off: Module 3 (AutoML v0.1–v0.3) → Module 4 (v0.4)

**From:** R   **To:** A   **Date:** 2026-11-26

What v0.4 needs from module 3: the number to beat, how to plug into the
harness, the limitations to cite, and three traps. Details and evidence are in
`docs/10_LIMITATIONS_LOG.md` (one section per version) and the protocol in
`docs/07_EVALUATION_PROTOCOL.md`.

---

## 1. Where things are

| What | Where | Note |
|---|---|---|
| Code v0.1, v0.2 | `main` (v0.1), branch `module-3-v0_2` | v0.2 pushed, PR pending |
| Code v0.3 | branch `module-3-v0_3` (built on `module-3-v0_2`) | to be pushed after v0.2 is merged |
| Run configs | `experiments/configs/v0_{1,2,3}__*__20261126.yaml` | committed, 42 runs |
| Result files and validation probabilities | `experiments/results/<run_id>.json` and `.npy` | **gitignored: only on R's machine.** Ask R for a zip, or regenerate (v0.1 ≈ 1 h 20, v0.2 ≈ 2 h 30, v0.3 ≈ 30 min) |
| Diagnostics | `python scripts/analyse_version.py --version v0_X --date 20261126` | reads the saved files only |

## 2. The numbers to beat (validation 2015-H1, chance AP = 0.1512)

| Feature set | Best model | AP (3 seeds) | Notes |
|---|---|---|---|
| **extended** (21 fields, sensitivity) | **v0.2 LightGBM** | **0.2629** (0.2626–0.2633) | beats v0.1, `grade` and `int_rate` in 3/3 seeds; the v0.3 ensemble loses to it in 3/3 |
| approved (6 fields, headline) | v0.3 average / v0.2 LightGBM | 0.2109 / 0.2103 | every family sits at ≈ 0.21: the cap is the feature set (doc 10 L1.4, L2.1) |
| reference | week-2 baseline (logreg, C = 1) | 0.2095 | |

Compare v0.4 with **v0.2 LightGBM on the same feature set and seed**, using its
recorded validation probabilities:
`load_predictions("v0_2__lightgbm-<feature_set>__seed<seed>__20261126")`.

## 3. Plugging v0.4 into the harness

`scripts/run_automl.py --version v0_4 --trials 30` already loops over the two
feature sets and the seeds 42, 43, 44, and writes the seed summary. It needs
`src/automl/v0_4.py` to expose:

- `MODELS`, a list of names;
- `run(X_train, y_train, X_valid, y_valid, *, cv, n_trials, seed, columns,
  feature_set, references, date, overwrite=False)`, returning, per model, the
  keys that `record_version` and `leaderboard` read: `best_params`, `cv_mean`,
  `cv_std`, `cv_folds`, `n_trials`, `n_folds`, `valid`, `valid_ci`,
  `train_metric`, `seconds`, `trials`, `p_valid`, `compare`.

`src/automl/v0_2.py` is the shortest example: it adds its predecessor to
`references`, calls `compare_to_references`, then `record_version`. If the
FT-Transformer is wrapped as an sklearn estimator with `fit`/`predict_proba`,
`run_automl(..., builders={"ft_transformer": build}, spaces={...})` does the
search, the refit and the bootstrap for you.

Rules the harness assumes (doc 07 §2):

- **30 trials × 4 rolling-origin folds** for tuned v0.4 configurations;
  v0.3 runs no new search;
- the search objective is the **mean AP on the folds**; validation scores the
  refitted winner **once**;
- the test block is excluded from the returned train/validation analysis frames,
  although the loader currently reads test dates for a temporal-order assertion.

## 4. Three traps

1. **Early stopping must not read the validation block.** The docstring of
   `src/models/deep.py` says it should; with our protocol that would tune on
   the block we report, and make the v0.4 number optimistic against v0.1–v0.3,
   which never saw it. Use an inner split taken from the **end of each training
   fold** (for example its last 6 months), and the end of the training block
   (2014-H2) for the final refit. Please correct that docstring.
2. **Fold scores are not comparable across differently built models.** The v0.3
   stacking skipped the first window and looked better than LightGBM on the
   folds while losing on validation (doc 10 L3.3). Quote validation for the
   comparison, and compare fold scores on matched windows only.
3. **Probabilities are too low on validation for every model**: mean predicted
   PD 0.140–0.142 against 0.151 observed, because the default rate rose from
   0.1325 (train) to 0.1512 (validation) (doc 10 L1.6, L2.5, L3.4). Ranking is
   unaffected; Brier and ECE are not. If you calibrate, fit the calibrator on a
   block later than the training rows, such as the out-of-fold predictions of
   the last window (2014-H2), never on validation if validation is what you
   report.

## 5. The limitation v0.4 should cite

**L3.1: the v0.1–v0.3 members make the same errors.** The correlation of their
errors y − p is 0.995–0.997 on the extended set, so no combination of them
helps (v0.3 loses to LightGBM alone). An FT-Transformer is worth having even at
a similar AP **if it errs elsewhere**. Measure it before claiming it:

```python
from src.models.ensemble import diversity_report
diversity_report({"lightgbm": p_lgbm, "ft_transformer": p_ft}, y_valid)  # error correlation
```

If the error correlation with LightGBM is clearly below 0.995, a v0.4 + LightGBM
average or stack becomes worth testing with `src/models/ensemble.py`
(out-of-fold windows, `forward_scores`). Also open: L3.2 (the stacker is fitted
where members look alike) and L2.6 (the gain over `int_rate` must be confirmed
on test, once, in week 4).

## 6. Still owed to you or by you

- **Review asked of A:** the presorted fast path for average precision in
  `src/evaluation/metrics.py` (`_resampler`), merged in PR #10. It reproduces
  every week-2 interval exactly and equals sklearn to 1e-12 in
  `tests/test_metrics.py::test_fast_resampled_ap_equals_sklearn`.
- **Doc 11 §4 and §6** can now be filled: §4 cites L3.1, §6 compares with the
  table in section 2 above.
- **Week 4:** the test block is scored once, for the final model only. On
  current evidence that is v0.2 LightGBM on the extended set, unless v0.4 beats
  it by the decision rule (doc 07 §2.4).
