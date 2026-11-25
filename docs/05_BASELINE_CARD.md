# 05 — Baseline Card

> **Milestone 2 · Owner: Module 2**
> Covers *Step 2.3 — "Implement your baseline solution, justify the model
> calibration"*.
> Feeds the report sections **Presentation of your models** and
> **Evaluation, comparison with the baseline**.
> Notebook: `notebooks/step2_standard_solutions/2.4_baseline_and_calibration.ipynb`.

Every later model is judged against the numbers on this card. If the baseline is
weak because it was built carelessly, every improvement you report afterwards is
inflated — and a grader who notices will discount the whole comparison.

---

## 1. The trivial baselines

Before the real baseline, record what costs nothing to beat. If a model does not
clear these, it has learned nothing.

| Baseline | Rule | Primary metric | Notes |
|---|---|---|---|
| Majority class | always predict the training majority class | Validation PR-AUC: **0.198179** | Accuracy 0.801821; precision, recall and F1 are 0 at the default class decision. |
| Stratified random | sample a class using the training class proportions (seed 42) | Validation PR-AUC: **0.198351** | Accuracy 0.708859; recall 0.155424. This is one seeded draw, not a model-selection result. |
| Single best feature | threshold on one variable | **Not run** | Blocked until Module 1 confirms a point-in-time-safe feature list; selecting from unverified columns would invalidate the comparison. |

> **Stale — recompute.** The numbers in this section were measured on the
> superseded 2016/2017 split over the unbounded cohort. That split put
> right-censored vintages in validation and test (only 40.6% of 2017 issuance
> and 12.1% of 2018 issuance survived the resolved-status filter), so the
> prevalence shift below is a filter artefact, not market drift. The frozen
> protocol is now train 2012-01…2014-12 / validation 2015-01…2015-06 /
> test 2015-07…2015-12 on 589,249 loans — see `docs/04` sections 1 and 2.
> Re-run the trivial baselines against the new validation block before citing
> any figure here.

These are validation-only references. Under the superseded split the training
cohort had 847,158 loans (131,330 positive; prevalence 0.155024) and validation
120,512 loans (23,883 positive; prevalence 0.198179). The prevalence shift was
supports retaining the out-of-time split. No test labels or test metrics were
used here.

---

## 2. The reference baseline

| Field | Value |
|---|---|
| Model | L2-regularized logistic regression |
| Why this model | Interpretable additive log-odds baseline, fast to fit, and a standard binary-classification reference. |
| Features used | **Not fitted:** waiting for Module 1 to confirm which candidate fields are available at the loan decision. The data dictionary currently marks candidates Unverified. |
| Preprocessing applied | Median numeric imputation with missingness indicators, standard scaling, constant categorical imputation, and one-hot encoding; all are inside the unfitted Pipeline and fit on train only. |
| Hyperparameters | Starting point: `C=1.0`, L2 penalty (scikit-learn default), `solver="lbfgs"`, `max_iter=1000`, `class_weight=None`. Tune only under the frozen 30-trial budget. |
| Random seed | 42 |
| Training time | Not measured; the reference model has not been fitted pending the approved feature list. |

### 2.1 Hyperparameter justification

- `C=1.0`: starting regularization strength; tune only through the
  pre-registered 30-trial budget and four rolling-origin folds on training data.
- L2 penalty: scikit-learn's default; shrinks correlated coefficients and
  reduces variance.
- `solver="lbfgs"`: deterministic, suitable for L2 logistic regression.
- `max_iter=1000`: allows convergence on the one-hot encoded feature matrix;
  convergence warnings must be investigated, not suppressed.
- `class_weight=None`: preserve the natural training prior for interpretable
  probability estimates; class weighting can be compared later under the same
  budget.

---

## 3. Model calibration

> *Step 2.3 asks you to "justify the model calibration". This is the part teams
> skip, and it is worth asking about at the oral.*

**Calibration is not accuracy.** A model is calibrated when, among the cases it
assigns probability *p*, a fraction *p* really are positive. A model can rank
perfectly (high AUC) and still be badly calibrated — and if your business case
in doc 00 §2.2 needs a probability rather than a ranking, calibration is the
property that matters.

| Field | Value |
|---|---|
| Is a calibrated probability required by the business case? | Undetermined: `docs/00_PROJECT_CHARTER.md` §2.2 does not yet state the decision costs or whether the output must be a probability. |
| Calibration measured by | Brier score, 10-bin ECE, and reliability diagram, using `src/evaluation/`. |
| Observed calibration | Not measured for the reference model; it has not been fitted. |
| Calibration method applied | Provisional candidate: sigmoid (Platt) calibration, only if probability calibration is required. |
| Fitted on | Validation only; not yet fitted. Never fit on test. |
| Effect on the ranking metric | Sigmoid calibration is strictly monotone and preserves ROC-AUC and PR-AUC; this is a property of the method, not yet an observed result for this model. |

### 3.1 Reliability diagram

Not produced: the reference model is blocked on the approved feature list. Do
not interpret a diagram until it is generated from validation predictions.

### 3.2 Decision threshold

No operating threshold is selected yet. The false-negative and false-positive
costs in `docs/00_PROJECT_CHARTER.md` §2.2 are not defined. Do not report 0.5 as
a business threshold; set the costs first, then select the threshold on
validation only.

---

## 4. Baseline results

| Metric | Train | Validation | Test (once, at the end) |
|---|---|---|---|
| Primary PR-AUC | Not run — no approved features | Not run — no approved features | **Not scored; reserve test for final evaluation** |
| Secondary metrics | Not run | Not run | **Not scored** |
| Calibration (Brier / ECE) | Not run | Not run | **Not scored** |

**Train-validation gap:** Not available until the reference model is fitted
with Module 1's approved feature list.

**Uncertainty:** Not available for the reference model. Report a validation
interval during model selection; do not use the test interval until all
decisions are frozen.

---

## 5. Error analysis

Pending the fitted validation baseline. Choose slices only from validated,
non-sensitive fields and report subgroup sample sizes with each metric.

| Slice | n | Metric | Comment |
|---|---|---|---|
| Not run | | | Feature whitelist and reference model are pending. |

---

## 6. Reproduction

```bash
# Software checks only; empirical card numbers await approved features.
python -m pytest -q tests/test_baseline.py
```

The empirical results on this card are not yet reproducible because the
reference model has not been fitted. After Module 1 approves the feature list,
run notebook `notebooks/step2_standard_solutions/2.4_baseline_and_calibration.ipynb`
on the frozen train/validation split and record the exact execution command.
The test set remains untouched.
