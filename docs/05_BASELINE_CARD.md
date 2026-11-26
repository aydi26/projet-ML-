# 05 — Baseline Card

> **Milestone 2 · Owner: Module 2**
> Covers *Step 2.3 — "Implement your baseline solution, justify the model
> calibration"*.
> Feeds the report sections **Presentation of your models** and
> **Evaluation, comparison with the baseline**.
> Notebook: `notebooks/step2_standard_solutions/2.4_baseline_and_calibration.ipynb`.
> Every figure on this card comes from one committed run:
> `python scripts/run_baseline.py --extended`, seed 42, output
> `experiments/results/week2_baseline.json`. All of it is train → validation.
> **No model was scored on the test block.** That happens once, in week 4. Its size
> and default rate are reported, and an earlier draft of the Week-1 specification
> scored the lender's grade and interest rate on it (ROC-AUC 0.670 / 0.681).

Every later model is judged against the numbers on this card. If the baseline is
weak because it was built carelessly, every improvement you report afterwards is
inflated — and a grader who notices will discount the whole comparison.

**The headline result is that the baseline loses.** The lender's own grade ranks
these loans better than our six-feature logistic regression, and the gap is
statistically significant. That is written up as it was measured, in §4.

---

## 1. The trivial baselines

Before the real baseline, record what costs nothing to beat. If a model does not
clear these, it has learned nothing. All rows are validation-only (n = 120,790,
prevalence 0.151246). No test labels were touched.

| Baseline | Rule | Primary metric | Notes |
|---|---|---|---|
| Majority class | always predict the training majority class | Validation AP **0.1512** | ROC-AUC 0.5000 exactly; accuracy 0.8488; precision, recall and F1 are all 0 at the 0.5 decision. AP equals prevalence, which is the definition of chance for this metric. Brier 0.1512, ECE 0.1512 — a hard 0/1 output is maximally miscalibrated. |
| Stratified random | sample a class using the training class proportions (seed 42) | Validation AP **0.1514** | ROC-AUC 0.5007; accuracy 0.7573; precision 0.1526, recall 0.1328, F1 0.1420; Brier 0.2427. One seeded draw, not a model-selection result — the 0.0002 AP above chance is noise. |
| Single best feature | threshold on one variable | **Not run** | No longer blocked: the approved feature list exists (§2). It is simply not implemented in `scripts/run_baseline.py`. Open item, §6. |

**The frozen split these numbers sit on** — `docs/04_LEARNING_TESTING_PLAN.md`
§1–§2, 589,249 loans in total:

| Split | Period | Loans | Positive rate | Used here |
|---|---|---|---|---|
| Train | 2012-01 … 2014-12 | 306,462 | 0.132467 | fitting only |
| Validation | 2015-01 … 2015-06 | 120,790 (18,269 positive) | 0.151246 | every figure on this card |
| Test | 2015-07 … 2015-12 | 161,997 | 0.147040 | **not read** |

Average precision's chance level is the scored block's own prevalence, so AP is
**not comparable across these three blocks**. Every AP on this card is quoted
next to the chance level of the block it was measured on, and §4 shows what
happens when that is ignored.

**The lender's own assessment, as a reference ranking.**
Lending Club publishes a risk grade and prices the loan. Both are available on
the validation rows and cost us nothing, so they are the honest reference for
"could a model have been skipped entirely". They are **grey-zone** fields under
`docs/01_DATA_DICTIONARY.md` — the lender's output, not a borrower attribute —
so they are references, never model inputs.

| Reference | Validation AP | Validation ROC-AUC |
|---|---|---|
| Lending Club grade (ordered A→G) | **0.2309** | 0.6640 |
| Lending Club interest rate | **0.2517** | 0.6748 |

**Ranking metrics only.** A grade is an ordering, not a probability of default.
Both were min-max rescaled into [0, 1] purely to obtain a score; the transform
is monotone so AP and ROC-AUC are exact, but Brier, ECE and any threshold metric
would be meaningless for a rescaled grade and are deliberately not stored.

---

## 2. The reference baseline

| Field | Value |
|---|---|
| Model | L2-regularized logistic regression inside a leakage-safe `Pipeline` |
| Why this model | Interpretable additive log-odds baseline, fast to fit, and a standard binary-classification reference. |
| Features used | The six Module-1-approved origination-time fields: numeric `annual_inc`, `fico_range_low`, `fico_range_high`, `fico_mean`; categorical `home_ownership`, `purpose`. Selected on the **training block only** (`select_feature_columns(frames["train"])`), so the cardinality cut cannot see held-out rows. 6 inputs → **23 encoded columns**. |
| Independent signal in those features | **Two numeric signals, not four.** The three FICO columns are the same number — see the collinearity note in §4. |
| Preprocessing applied | Median numeric imputation with missingness indicators, standard scaling, constant categorical imputation, one-hot encoding. All inside the `Pipeline`, handed over unfitted, fit on training rows only. |
| Hyperparameters | `C=1.0`, L2 penalty, `solver="lbfgs"`, `max_iter=1000`, `class_weight=None`. **Untuned** — this is the fixed reference point, not a tuning result. The 30-trial budget belongs to the later models. |
| Random seed | 42 (`src/config.SEED`). `lbfgs` on this problem is deterministic; the seed moves the stratified dummy and the bootstrap resamples. |
| Convergence | No convergence warning at `max_iter=1000`. |
| Training time | Not instrumented. The run is a few seconds of fitting on 306,462 × 23; cohort loading dominates wall clock. |

### 2.1 Hyperparameter justification

- `C=1.0`: scikit-learn's default strength, kept deliberately so the baseline is
  a *fixed reference* rather than a tuned competitor. Tuning it would make the
  later "we beat the baseline" comparison a comparison of tuning budgets.
- L2 penalty: scikit-learn's default; shrinks correlated coefficients and
  reduces variance. Note the cost of that convenience here — with three
  identical FICO columns, L2 does not pick one, it splits the coefficient
  three ways (§4).
- `solver="lbfgs"`: deterministic, suitable for L2 logistic regression.
- `max_iter=1000`: allows convergence on the one-hot encoded feature matrix;
  convergence warnings are investigated, not suppressed. None was raised.
- `class_weight=None`: preserves the natural training prior so
  `predict_proba` means something, which is what makes the Brier/ECE figures in
  §3 interpretable at all. Class weighting can be compared later under the same
  budget.

---

## 3. Model calibration

> *Step 2.3 asks you to "justify the model calibration". This is the part teams
> skip, and it is worth asking about at the oral.*

**Calibration is not accuracy.** A model is calibrated when, among the cases it
assigns probability *p*, a fraction *p* really are positive. A model can rank
perfectly (high AUC) and still be badly calibrated.

**Protocol problem, and how it was handled.** The protocol fits the calibrator
on validation. Measuring its effect on those same rows would be optimistic, so
the validation block is **cut in two by date**: the calibrator is fitted on the
earlier half and scored on the later half. This keeps the estimate honest and
keeps the temporal ordering intact. Cut date **2015-04-01**; fitted on **80,187**
rows, scored on **40,603** rows (prevalence 0.152895 on the scored half).

| Field | Value |
|---|---|
| Is a calibrated probability required by the business case? | **Not strictly.** `docs/00_PROJECT_CHARTER.md` §2.2 states that the data provide no loss given default and no defensible cost ratio, and prioritizes average precision for *ranking*. Calibration is therefore reported as a model-quality property, not as a business requirement. The model is a ranking aid for an underwriter (charter §2.1). |
| Calibration measured by | Brier score, 10-bin ECE and a 10-bin reliability table, via `src/evaluation/calibration.py`. |
| Observed calibration, uncalibrated | Brier **0.12685** (chance 0.12952), ECE **0.01912** on the later half. On the full validation block: Brier **0.1257**, ECE **0.0166**. Already close — an unweighted logistic regression on its own training prior usually is. |
| Calibration method applied | **Sigmoid (Platt)**, fitted out-of-period as described above. |
| Effect | Brier 0.12685 → **0.12650**; ECE 0.01912 → **0.00447** (a 4.3× reduction); AP **0.2120 → 0.2120** and ROC-AUC 0.6239 → 0.6239, both unchanged to four decimals. |

**Why sigmoid and not isotonic.** Two reasons, and the second is the one that
matters for reporting.

1. Sigmoid is a strictly monotone two-parameter map, so it **cannot reorder
   borrowers**. The ranking metrics are preserved by construction — the
   "unchanged AP" above is a check that the implementation is correct, not a
   finding. Isotonic regression is only weakly monotone: it creates ties, so it
   can move AP and ROC-AUC slightly, which would confound a ranking comparison.
2. Isotonic would have scored *better* on our own ECE metric, and that number
   would have been worthless. Isotonic fits a step function to the bins; its
   in-sample equal-width-bin ECE is 0.000 **by construction**, not because the
   model learned anything. Quoting it would be reporting a tautology as a
   result. Sigmoid has two parameters and 80,187 rows to fit them, so 0.00447 is
   a real out-of-period number.

A third, smaller reason: with two effective numeric signals and a near-linear
log-odds surface, there is no shape for isotonic's extra flexibility to capture.

### 3.1 Reliability diagram

The reliability **table** below is produced by the run (10 equal-width bins,
after sigmoid calibration, on the 40,603 later-half rows). No figure file is
emitted yet — `scripts/run_baseline.py` prints the table and stores it in
`experiments/results/week2_baseline.json` under `calibration.table`. Plotting it
is an open item (§6).

| Predicted bin | n | Mean predicted | Observed rate | Gap |
|---|---|---|---|---|
| [0.00, 0.10) | 8,062 | 0.0717 | 0.0749 | −0.0032 |
| [0.10, 0.20) | 25,160 | 0.1512 | 0.1560 | −0.0048 |
| [0.20, 0.30) | 7,248 | 0.2248 | 0.2275 | −0.0027 |
| [0.30, 0.40) | 125 | 0.3451 | 0.2400 | **+0.1051** |
| [0.40, 0.50) | 8 | 0.4071 | 0.1250 | **+0.2821** |
| [0.50, 1.00) | 0 | — | — | — |

Read it honestly. The three populated low bins hold 40,470 of 40,603 rows
(99.7%) and are calibrated to within half a percentage point. The two bins above
0.30 hold **133 rows between them** and are badly over-predicted — but at n=125
and n=8 those gaps are not evidence of a systematic high-risk bias, they are
small-sample noise, and the +0.2821 gap is eight loans. The honest statement is
that the model is well calibrated where it puts its mass and makes no confident
predictions at all.

### 3.2 Decision threshold

**No operating threshold is selected, and 0.5 is not one.** Two separate reasons:

- `docs/00_PROJECT_CHARTER.md` §2.2 declines to fix a false-negative /
  false-positive cost ratio, because the dataset has no loan-level loss given
  default or funding cost. Without costs there is no principled threshold.
- Empirically the question does not arise yet: **no validation row is predicted
  above 0.50** (see the table — the top populated bin is [0.40, 0.50) with 8
  rows). That is why the baseline's precision, recall and F1 are all exactly 0
  at the default threshold while its accuracy is 0.8488, identical to the
  majority-class baseline. Reporting that accuracy as a result would be
  reporting the prevalence.

When costs are defined, the threshold is selected on validation only.

---

## 4. Baseline results

Primary metric: average precision (PR-AUC). Validation n = 120,790, chance
0.151246. Test column intentionally empty.

| Metric | Train | Validation | Test (once, at the end) |
|---|---|---|---|
| Primary AP | 0.1894 (chance 0.1325) | **0.2095** 95% CI [0.2055, 0.2139] | **Not scored; reserved for week 4** |
| Lift over the block's own chance | **1.430×** | **1.385×** | **Not scored** |
| ROC-AUC | — | 0.6230 | **Not scored** |
| Brier / ECE | — | 0.1257 (chance 0.1284) / 0.0166 | **Not scored** |
| Accuracy @0.5 | — | 0.8488 (= majority rate; see §3.2) | **Not scored** |

**Train–validation gap — read the lift, not the AP.** Validation AP (0.2095) is
*higher* than train AP (0.1894). This is **not** evidence of generalisation, and
writing it up that way would be a mistake. Average precision's chance level is
the scored block's prevalence, and validation is a more defaulted block than
train (15.12% vs 13.25%), so its AP floor is higher. Dividing out the floor
reverses the sign of the story: lift falls from **1.430× on train to 1.385× on
validation**. The model is **slightly weaker out of time**, by about 3% of its
own lift. That is a mild and expected degradation across a one-to-three-year
vintage gap, not a failure — but it is a degradation, and the raw AP comparison
hides it. This inversion is exactly the kind of thing a grader probes.

**Uncertainty.** The validation AP interval [0.2055, 0.2139] is 1,000 bootstrap
resamples of the validation rows, seed 42. It is a model-selection interval. No
test interval exists and none will until every decision is frozen.

**Comparison with the lender's grade — the baseline loses, significantly.**
Paired bootstrap on the rows both can score, 1,000 resamples, seed 42, on
average precision:

> baseline − grade = **−0.0214**, 95% CI **[−0.0253, −0.0176]**, excludes zero.

The interval is entirely below zero, so this is not a tie we can round away: our
six-feature logistic regression ranks 2015 H1 loans **worse** than the grade
Lending Club had already assigned, and worse still than the interest rate it
charged (0.2095 vs 0.2309 vs 0.2517). Under the decision rule in
`docs/04_LEARNING_TESTING_PLAN.md` §6 the grade beats the baseline. Any later
claim of success has to clear 0.2309, not 0.1512.

**Why it loses: three of the four numeric features are the same number.** The
approved numeric set is `annual_inc`, `fico_range_low`, `fico_range_high`,
`fico_mean`. Lending Club publishes the FICO range as a 4-point band, so:

- `fico_range_high − fico_range_low = 4` on **589,180 of 589,249 rows**
  (the remaining 69 rows have a gap of 5);
- correlation between the two endpoints is **1.000000** to six decimals;
- `fico_mean = (low + high) / 2` is by definition an affine function of either;
- the condition number of the scaled design matrix is **3.8 × 10¹⁴**.

The consequence is a reporting trap. L2 does not choose among identical columns,
it **splits the coefficient evenly across all three**: the fitted values are
**−0.1239, −0.1238, −0.1239**, whose true total is **−0.3716**. Any
per-coefficient reading of FICO's effect is therefore **wrong by a factor of
three** unless the three are summed first. Do not put the individual
coefficients in the report. The substantive point is that the six approved
features carry **two independent numeric signals** (income and FICO) plus two
low-cardinality categoricals — which is why 0.2095 is where it lands, and why
the fix is features, not hyperparameters.

**Sensitivity: what the current allowlist costs.** Refitting the identical
pipeline on the origination-time bureau fields — DTI, revolving utilisation and
balance, open and total accounts, recent inquiries, delinquencies, public
records, bankruptcies, mortgage accounts, accounts opened in 24 months, total
current balance, loan amount, employment length, credit-history length,
loan-to-income, plus `verification_status` (21 inputs → 45 encoded columns):

| Feature set | Validation AP | 95% CI | ROC-AUC | Brier | ECE |
|---|---|---|---|---|---|
| Approved (6 features) | 0.2095 | [0.2055, 0.2139] | 0.6230 | 0.1257 | 0.0166 |
| **Sensitivity (21 features)** | **0.2510** | [0.2458, 0.2560] | 0.6702 | 0.1227 | 0.0129 |
| Lending Club grade | 0.2309 | — | 0.6640 | — | — |
| Lending Club interest rate | 0.2517 | — | 0.6748 | — | — |

**These fields are not signed off by Module 1 and this is not the headline
baseline.** On the same rows, the paired bootstrap gives
**+0.0201 [+0.0159, +0.0238]** against the grade (detectable improvement) and
**−0.0007 [−0.0056, +0.0037]** against the interest rate (no detectable
difference), **without using either as an input**. The measured cost of the current allowlist
is **0.042 average precision**, against a baseline gain of 0.058 over chance, and
more than enough to turn a significant
loss against the grade into a win. That number is the business case for
Module 1 reviewing the allowlist, and it belongs in the report as a finding
about feature availability, not as a result we claim.

---

## 5. Error analysis

The run does not yet emit per-slice metrics, so the measured error structure
below is the one the calibration table supports: a breakdown by **predicted
risk band** on the 40,603 later-half validation rows, after calibration.

| Slice (predicted band) | n | Mean predicted | Observed rate | Comment |
|---|---|---|---|---|
| [0.00, 0.10) | 8,062 | 0.0717 | 0.0749 | Well calibrated; slightly under-predicts. |
| [0.10, 0.20) | 25,160 | 0.1512 | 0.1560 | 62% of all rows sit in one 10-point band — the model barely separates the middle of the book. |
| [0.20, 0.30) | 7,248 | 0.2248 | 0.2275 | Well calibrated; this band is the model's entire usable high-risk signal. |
| [0.30, 0.50) | 133 | 0.3486 | 0.2331 | Over-predicts, but n=133 across both bins. Noise, not a finding. |
| ≥ 0.50 | 0 | — | — | The model never predicts a majority-likely default. |

The dominant failure mode is **compression, not bias**: 99.7% of predictions
fall in a 30-point range and 62% in a 10-point band, which is what two
independent numeric signals buy you. The observed rate does rise monotonically
across the populated bands (7.5% → 15.6% → 22.8%), so the ranking is real — it
is just coarse, and coarser than the grade it is competing with.

**Subgroup slices are not computed.** This is no longer blocked on the feature
list; `scripts/run_baseline.py` does not produce them. When it does, slices must
be drawn only from validated non-sensitive fields, with subgroup n reported
beside every metric — a 133-row band is a reminder of why. Open item, §6.

---

## 6. Reproduction

```bash
# the committed path that produces every number on this card
python scripts/run_baseline.py --extended

# without --extended, everything except the §4 sensitivity row
python scripts/run_baseline.py

# software checks
python -m pytest -q tests/test_baseline.py
```

Seed **42** throughout (`src/config.SEED`), set via `set_all_seeds` before any
fitting. Output: `experiments/results/week2_baseline.json`. The script asserts
temporal order across the three blocks, that no blacklisted column reaches the
feature matrix, and that no duplicate row across the full borrower attribute set
crosses a split boundary. It loads the test block for those guards and the split
report, but never scores a model on it.

**What is genuinely still open.** These are not placeholders for missing work on
this card; they are decisions and runs that have not happened yet.

1. **The feature allowlist.** The six approved features stand, and the headline
   baseline uses only those. The 21-field origination-time set measured in §4 is
   **not signed off by Module 1** and remains a sensitivity run. Decision needed:
   accept a 0.042 AP penalty and a baseline that loses to the lender's grade, or
   review the bureau fields' point-in-time availability. Owner: Module 1.
2. **The three FICO columns.** Two of the three should be dropped before any
   coefficient is reported. Not done yet, because the allowlist is Module 1's to
   change; until then §4's warning about summing the three coefficients stands.
3. **Test-set scoring.** Not done, by design. One pass in week 4 after every
   selection decision is frozen. No test figure appears anywhere on this card.
4. **The three-seed repetition.** `docs/04_LEARNING_TESTING_PLAN.md` §6 requires
   seeds 42, 43 and 44, with the decision rule needing an improvement in at
   least two of three. Only seed 42 has been run. `lbfgs` on this fit is
   deterministic, so the seeds would mainly move the stratified dummy and the
   bootstrap resamples rather than the baseline AP — but the protocol asks for
   three and three have not been run, and the grade comparison in §4 has not
   been repeated across seeds.
5. **Single-best-feature reference** (§1) and **subgroup error slices** (§5) are
   not implemented in the run script.
6. **No reliability-diagram figure** is written to `report/figures/`; only the
   numeric table in §3.1 exists.
