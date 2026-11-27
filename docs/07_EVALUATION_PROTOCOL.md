# 07 — Evaluation Protocol

> **Milestone 3 · Owner: Module 3**
> Covers *Step 2.5 — "define your evaluation protocol"* and
> *Step 3.4 — "Analyze and critique your results using an evaluation protocol"*.
> Feeds the report section **Results → Metrics**.

This document is the contract that makes model comparisons meaningful. Every
model in `src/automl/` is measured by it. It was written on 2026-11-26, while
the first full v0.1 run was executing and before any of its results had been
read; sections 4 and 5 are filled from those results afterwards, and any later
change to sections 1–3 is logged in section 7.

The split, the folds and the population are frozen by Module 2 in
`docs/04_LEARNING_TESTING_PLAN.md`. This document does not repeat them; it fixes
how models are searched, scored and compared on top of them.

---

## 1. Metric selection

### 1.1 Primary metric

| Field | Value |
|---|---|
| Metric | **Average precision** (`pr_auc` in the code): the area under the precision–recall curve, computed by `sklearn.metrics.average_precision_score` through `src/evaluation/metrics.py` |
| Why it fits the business case | The output is a risk ranking for an underwriter (doc 00 §2.1), so the metric must score a ranking, not a thresholded decision. Under a 13–15 % default rate, average precision moves when the riskiest-ranked loans are more often real defaults, which is what an underwriter reviewing the top of the list consumes. |
| Value for a random model | The prevalence of the block being scored: **0.1325** on train, **0.1512** on validation, **0.1470** on test. Always reported next to the metric (`pr_auc_chance`). |
| Value for a perfect model | 1.0 |
| Sensitive to class prevalence? | **Yes.** Average precision is not comparable across blocks of different prevalence: the week-2 baseline scores higher on validation (0.2095) than on train (0.1894) only because validation has more defaults. Across blocks, compare the lift over each block's own chance level, never the raw value. |

**Rejected alternatives.**

- *Accuracy* — an always-repay rule already scores 84.9 % on validation; it rewards ignoring the minority class.
- *ROC-AUC* — insensitive to prevalence, so it stays flattering under imbalance, and the week-1 specification fixed average precision as the success criterion. It is reported as a secondary metric.
- *F1 or recall at a threshold* — they need an operating threshold, and the snapshot carries no loss-given-default or funding cost from which to derive one (doc 00 §2.2). Choosing 0.5 by convention would be arbitrary.

### 1.2 Secondary metrics

| Metric | What it adds | Why it is not primary |
|---|---|---|
| ROC-AUC | A prevalence-free ranking summary, comparable with the literature | Flattering under imbalance; not the week-1 criterion |
| Brier score | Accuracy of the probability level, not only the ranking | Dominated by the irreducible variance of a ~15 % event, so it moves little between models |
| ECE (10 bins) | Calibration error, read with the reliability table | Says nothing about ranking |
| Train metric | The train–validation gap, the first over/underfitting signal | Not an estimate of generalisation |
| Fold scores (4) and their spread | Stability of a configuration across vintages | Measured on the training block only |

Precision, recall and F1 at a threshold are computed by `evaluate()` but are not
reported for model selection: without a cost ratio, no threshold is defensible
(see above).

### 1.3 Calibration metrics

The business case needs a ranking first; probabilities matter for the Brier
score, the ECE and any later pricing discussion. Calibration is therefore
measured (Brier, ECE) but **not** used to select models. When a model is
calibrated, the map is fitted on validation rows only (doc 04 §5, vector 7). A
strictly monotone map (Platt/sigmoid, temperature) leaves the ranking, and so
average precision and ROC-AUC, unchanged; isotonic regression creates ties and
can move them slightly. The linear SVM of v0.1 is wrapped in a Platt map fitted
by 3-fold cross-validation inside the training rows it is given, because
`LinearSVC` outputs a margin, not a probability.

---

## 2. Comparison rules

### 2.1 Equal budget

**Every model family gets the same search budget: 30 Optuna TPE trials, each
trial scored by the mean average precision over the same 4 rolling-origin
folds.** It is enforced in code: every version calls the single function
`src/automl/pipeline.py::search_hyperparameters`, with one `n_trials` and one
list of folds, and the run records `n_trials` and `n_folds` for each model.

| Family | Budget (trials × folds) | Search method | Search space |
|---|---|---|---|
| Week-2 baseline (C = 1) | none — fixed reference | — | — |
| v0.1 logistic regression | 30 × 4 | Optuna TPE, seeded, no pruning | `C` ∈ [1e-4, 1e2], log |
| v0.1 decision tree | 30 × 4 | same | `max_depth` 2–20, `min_samples_leaf` 20–5,000 (log), `criterion` |
| v0.1 linear SVM | 30 × 4 | same | `C` ∈ [1e-4, 1e2], log |
| v0.2 random forest (bagging) | 30 × 4 | same | `max_features` 0.1–0.8, `min_samples_leaf` 20–2,000 (log), `max_samples` 0.1–0.5; 300 trees, fixed |
| v0.2 LightGBM (boosting) | 30 × 4 | same | `learning_rate` 0.01–0.2 (log), `n_estimators` 100–1,000 (log), `num_leaves` 8–256 (log), `min_child_samples` 20–2,000 (log), `colsample_bytree` 0.4–1.0 |
| v0.3 average (soft voting) and stacking | 0 — the members keep the hyperparameters of their own 30-trial searches | none | only the stacking weights are learned, on out-of-fold predictions |
| Grid-search check of the v0.1 baselines | 13 × 4 (logreg), 50 × 4 (tree) | exhaustive `GridSearchCV` | inside the TPE space above; a check, not a version (below) |
| v0.4 out-of-course | 30 × 4 | same, or the same number of configurations if module 4 searches differently | doc 11 |

**The baseline is untuned, and this is handled explicitly rather than hidden.**
The week-2 baseline is a logistic regression with `C = 1` on the approved
features. v0.1's logistic regression on the *same* features is exactly that
model with the full 30-trial budget, so it is the **tuned baseline**: comparing
later versions with it removes the "tuned newcomer against an untuned baseline"
bias. The fixed `C = 1` baseline stays in the tables as the reference the
week-2 report published.

Why no pruning, and why trials run one at a time: pruning stops weak trials
early, so different families would receive different amounts of computation;
parallel trials finish in a machine-dependent order and would change which
configurations TPE proposes next.

**Why TPE and not a grid, and the grid run as a check.** The course labs
establish a baseline's configuration with an exhaustive `GridSearchCV`. The
versions use TPE instead, for two reasons:

- **The equal-budget rule is in trials.** A grid's size is the product of the
  values per knob, so it grows with the number of knobs. LightGBM has five
  knobs: four values each is already 1,024 configurations, 34 times the
  30-trial budget, and four values per knob is too coarse to find its optimum.
  A grid would give each family a different budget.
- **For the one-knob families TPE is already dense.** 23–28 of the 30 logreg
  and linear-SVM trials score within 0.001 of the best (§4).

The v0.1 baselines are small enough for a grid. The grid is therefore run on
them as a check, not as a version (`src/automl/grid.py`,
`scripts/run_grid_search.py`, seed 42, both feature sets):

- The logistic regression gets 13 values of `C`, two per decade from 1e-4
  to 1e2.
- The decision tree gets 5 depths × 5 leaf sizes × 2 criteria.
- The grid uses the same pipeline, the same folds as explicit index pairs, the
  same score (mean fold AP of P(y = 1)), and the same refit on the whole
  training block. A test checks that a grid point scores exactly what
  `cross_validate`, the TPE objective, gives.
- It answers one question: does the exhaustive grid land where TPE landed?
- It changes no version and no winner. Results: doc 10, L1.1.

### 2.2 Identical everything else

| Held constant | Value |
|---|---|
| Splits | Train 2012-01…2014-12, validation 2015-01…2015-06, test 2015-07…2015-12 (doc 04 §2.2) |
| Search folds | The 4 rolling-origin folds of doc 04 §2.3, positions into the training block; splitter objects such as `KFold` are refused by `_check_folds` |
| Feature sets | `approved` — Module 1's allowlist (6 inputs, 23 encoded columns, 21 after `decorrelate`); `extended` — the 21 week-2 sensitivity fields, **a sensitivity, not the headline**, until Module 1 signs them off |
| Preprocessing | Module 1's `build_preprocessor`, refitted per fold inside the Pipeline; scaling only for linear families |
| Class weighting | None, for every family (as the week-2 baseline) |
| Label definition | Doc 01 §3.1, unchanged |
| Metric computation code | One shared implementation, `src/evaluation/metrics.py` (`evaluate`, `bootstrap_ci`, `compare`) |
| Seeds | 42, 43, 44 — fixed in `src/automl/experiment.py::SEEDS` before any result was seen; each seeds the search and the models |
| Test block | Not returned by `load_experiment_data`: only its `issue_d` values are read, for one temporal-order assertion. No version receives a test row (report §3.2) |

### 2.3 Uncertainty

| Field | Value |
|---|---|
| Method | Both: a bootstrap over validation rows (sampling variance) **and** three seeds (training and search variance) |
| Resamples / seeds | 1,000 resamples per interval; seeds 42, 43, 44 |
| Interval reported | 95 % percentile interval |
| Paired comparisons | `compare()` resamples the **same** rows for both models, so their shared noise cancels |

The bootstrap answers "how much would this score move on another validation set
of the same size"; the seeds answer "how much does it move if we re-run the
search and the training". They are reported separately, never merged.

### 2.4 Decision rule

**Model A is declared better than model B when, on the validation block, the
95 % paired-bootstrap interval of the average-precision difference A − B lies
entirely above zero in at least two of the three seeds.**

- If the interval contains zero, the result is **"no detectable difference"**,
  not a win for the higher point estimate.
- Two individual intervals that overlap are **not** evidence of no difference,
  and two that do not overlap are not required for a difference: only the
  interval on the difference answers the question.
- This is the rule of doc 04 §6 and of the week-1 success criterion; the code
  counts it per reference (`wins_<reference>` in the seed summary).
- References every version is compared with: the week-2 baseline, the lender's
  grade and the lender's interest rate. The grade and the rate are grey-zone
  orderings, used as references only, never as features.

The **test block** is scored once, in week 4, for the final model only, with the
same rule. A selection decision taken after looking at test turns it into a
validation block, which must then be stated. *(What was actually done differs;
see the change log of 2026-11-27, §7.)*

---

## 3. Experiment tracking

Every run writes a record, so that any number in the report can be traced back.

| Field | Where |
|---|---|
| Configuration | `experiments/configs/<run_id>.yaml` (committed): version, model, feature set, columns, seed, budget, folds, best hyperparameters |
| Git state | in the config: commit hash and a `dirty` flag if uncommitted code was used |
| Metrics | `experiments/results/<run_id>.json` (gitignored): CV scores per fold, every trial, validation metrics and interval, paired comparisons |
| Validation probabilities | `experiments/results/<run_id>.npy` (gitignored), for paired comparisons by later versions and by Module 4 |
| Seed summary | `experiments/results/<version>__summary-<feature_set>__<date>.csv` |
| Environment | `requirements.txt` pins, installed in `.venv` (verified: no version differs from the pins) |

`run_id` convention: `<version>__<model>-<feature_set>__seed<seed>__<YYYYMMDD>`,
e.g. `v0_1__logreg-approved__seed42__20261126`. A committed config cannot be
overwritten silently (`save_config` refuses unless `--overwrite` is passed).

Reproduce a version: `python scripts/run_automl.py --version v0_1 --trials 30`.

---

## 4. Diagnostics run for every model

| Diagnostic | Purpose | Output | Status |
|---|---|---|---|
| Train vs validation gap | overfitting / underfitting | table (`train_pr_auc` beside `valid_pr_auc`, with lift over chance) | ✅ produced by every run |
| Fold scores and spread | stability across vintages | table (`cv_folds`, `cv_std`) | ✅ produced by every run |
| Search trace | was the budget exhausted, does the optimum sit on a bound? | the 30 trials in each result file | ✅ read for v0.1 (`scripts/analyse_version.py`): 23–28 of 30 trials within 0.001 of the best for the linear families, doc 10 L1.1 |
| Learning curve | is more data the bottleneck? | figure | ☐ not yet produced |
| Validation curve | is capacity the bottleneck? | figure | ☐ no figure yet; the tree's trials (depths 11–20, leaves 400–1,050) are read in doc 10 L1.2 |
| Reliability diagram | calibration | figure | ◐ v0.1: decile reliability table (doc 10 L1.6), no figure yet |
| Confusion matrix at a threshold | operating point | table | ✗ not produced: no defensible threshold (section 1.1) |
| Per-slice performance | failure modes | table | ✅ v0.1: by issue month, lender grade, verification status, home ownership (`scripts/analyse_version.py`) |
| Error analysis | what is systematically missed | prose | ✅ v0.1: doc 10 L1.1–L1.7 |

---

## 5. Failure-mode analysis

For each version, the slices it fails on, and whether the failure is shared by
every model (a data or problem limitation) or specific to one (a model
limitation). AP on the validation block, seed 42; "LC rate" is the lender's
`int_rate`, a reference only; the v0.2 column is LightGBM and the v0.3 column
stacking, both on the extended set. Produced by `scripts/analyse_version.py`.

| Slice | Baseline (approved) | v0.1 logreg (extended) | LC rate | v0.2 | v0.3 | v0.4 | Reading |
|---|---|---|---|---|---|---|---|
| Grade A (n = 30,625, prev. 0.058) | 0.0813 | 0.0945 | 0.0742 | 0.0982 | 0.0985 | | Within every grade A–F the model ranks better than the rate: its v0.1 weakness was between grades (doc 10 L1.3); v0.2 LightGBM also beats the rate overall |
| Grade C (n = 33,681, prev. 0.190) | 0.2110 | 0.2419 | 0.2053 | 0.2497 | 0.2489 | | idem |
| Grades E–F (n = 5,254) | 0.3217 / 0.4032 | 0.3581 / 0.4735 | 0.3396 / 0.4362 | 0.3765 / 0.5059 (LightGBM) | 0.3753 / 0.4997 | | The tree is best here (0.375 / 0.481): possible non-linearity in the high-risk tail, small samples |
| Home ownership MORTGAGE (n = 54,263) | 0.1689 | 0.2131 | 0.2191 | 0.2242 | 0.2225 | | Largest v0.1 gap to the rate, shared by every v0.1 model; closed by v0.2 LightGBM |
| Source-verified income (n = 49,542) | 0.2131 | 0.2469 | 0.2529 | 0.2580 | 0.2559 | | Second-largest v0.1 gap to the rate; closed by v0.2 |
| Issue month 2015-01 to 2015-06 | 0.198–0.221 | 0.237–0.260 | 0.236–0.259 | 0.247–0.274 | 0.245–0.272 | | No month fails: no drift visible within six months |

---

## 6. What would change our conclusion

The main claims this protocol is set up to test, and the observation that would
overturn each:

| Claim | Overturned if |
|---|---|
| The feature set, not the algorithm, limits performance (suggested by week 2) | A higher-capacity family on the **approved** features beats the tuned logistic regression by an interval excluding zero in 2 of 3 seeds |
| A model beats the lender's grade | The paired interval against `grade` contains zero in 2 of 3 seeds, or the gain vanishes on the test block in week 4 |
| The extended features add real signal | The extended-set gain is not reproduced on the test block, or disappears once the 2012 missingness indicators are removed |
| The ranking is stable over time | Fold scores trend downward with the vintage, or validation lift falls well below train lift |

---

## 7. Alignment with doc 04 and change log

Two statements in `docs/04_LEARNING_TESTING_PLAN.md` differ from what is applied
here, and are raised with Module 2 rather than silently overridden:

1. Doc 04 §3 says penalties are tuned "against the 2015-H1 validation block",
   while doc 04 §2.3 selects hyperparameters on the four training-block folds.
   This protocol applies §2.3: **hyperparameters are tuned on the folds only**,
   and validation scores each refitted winner once. Tuning on validation and
   then reporting validation would make the reported number optimistic.
2. Doc 04 §6 lists the baseline among the families that receive 30 trials; the
   week-2 baseline is in fact fixed at `C = 1`. Section 2.1 above resolves it:
   v0.1's logistic regression on the approved features is the tuned baseline.

| Date | Change | Reason |
|---|---|---|
| 2026-11-26 | Protocol written; first full v0.1 run executing, no result read | — |
| 2026-11-26 | Sections 4 and 5 filled from the v0.1 results; sections 1–3 unchanged | v0.1 run completed |
| 2026-11-26 | v0.2 column of section 5 filled; v0.1 logreg added as a reference of v0.2 (doc 10) | v0.2 run completed |
| 2026-11-26 | v0.3 column of section 5 filled; v0.2 LightGBM added as a reference of v0.3. Fold scores of combinations are compared on matched windows only (doc 10 L3.3) | v0.3 run completed |
| 2026-11-27 | **Recorded deviation from §2:** the test block was scored once, but for the winner of *every* version (baseline, v0.1–v0.4) and the two lender references, not for the final model only (`scripts/run_final_test.py`, Module 4). The selection stayed frozen beforehand: each version's representative and hyperparameters are read from its validation summary and seed-42 record, and no decision was taken after the scoring. The final model remains **v0.2 LightGBM on the extended set, chosen on validation**; test figures for the other versions are descriptive and must not be used to re-rank them | Recorded by Module 3 after the fact, so that §2 and the week-4 deliverable agree |
| 2026-11-27 | §2.1: the v0.2 and v0.3 rows filled from the code; **grid-search check** of the v0.1 baselines added (`scripts/run_grid_search.py`). It reads the folds and the training block. It adds one validation look per grid winner (4 in all): each is scored once, beside the TPE winner of the same family. That look is descriptive: no version, winner or test figure depends on it. Run by R on 2026-11-27 on uncommitted code (the four `grid__*` configs record `dirty: true`; the code is in the commit that adds them). Result: the grid lands where TPE landed (doc 10 L1.1, L1.2) |
| 2026-11-27 | **Feature-selection check** (course lab on feature selection, LAB 4): `scripts/run_feature_selection.py` runs an ANOVA filter, RFE and an L1 selector **inside** the pipeline, refitted per fold, on the extended set, with the v0.1 logistic regression and its recorded C. It reads the folds and the training block. The best fold configuration (L1, C = 0.1) adds one descriptive validation look, scored once and paired with the recorded v0.1 run; no version or winner depends on it. Run by R on 2026-11-27 on uncommitted code (the `featsel__` config records `dirty: true`; the code is in the commit that adds it). Result: no method improves on keeping every column (doc 10 L1.1) | Week-3 objective "experiment with feature selection"; makes the domain-review choice of feature sets explicit and checked | Course lab on grid search and ensembles (LAB 6); makes the TPE-vs-grid choice explicit and checked |
