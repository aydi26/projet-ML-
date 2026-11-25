# 04 — Learning & Testing Plan

> **Milestone 2 · Owner: Module 2**
> Covers *Step 2.2 — "Define the learning and testing plan: choice of data,
> construction of sets and evaluation methods for controlling overfitting,
> underfitting, data leakage"*. Repeated as *Step 3.3*.
> Feeds the report section **Data splitting for train/test**.
> Notebook: `notebooks/step2_standard_solutions/2.3_learning_testing_plan.ipynb`.

**Freeze this document before fitting anything.** A protocol decided after
seeing results is not a protocol.

---

## 1. Choice of data

*TODO — Which rows enter the study and which do not. Reference the filters in
`docs/01_DATA_DICTIONARY.md` §3.2 and state the population your conclusions are
valid for.*

---

## 2. Construction of the sets

### 2.1 Splitting strategy

| Option | When it is correct | Verdict here |
|---|---|---|
| Random split | rows exchangeable, no time axis, no grouping | Rejected |
| Stratified random | as above, with rare classes | Rejected: would shuffle future vintages into training |
| Grouped split | repeated entities (same customer / patient / device) | Rejected as the primary split: no borrower identifier is approved for grouping |
| Out-of-time split | the data has a time axis and the process drifts | **Selected** |

The cohort spans June 2007–December 2018 using `issue_d`, and the quality
analysis reports changing annual default rates and year-dependent missingness.
A shuffled split would train on future vintages and overstate performance under
temporal drift. The frozen primary protocol is therefore an **out-of-time
split**:
`issue_d <= 2016-12-31` for train,
`2017-01-01 <= issue_d <= 2017-12-31` for validation, and
`issue_d >= 2018-01-01` for test.

The population is restricted to 36-month individual loans with resolved terminal
outcomes. Conclusions do not generalize to 60-month loans, joint applications,
unresolved loans or later market vintages.

### 2.2 The three sets

| Set | Definition | Size | Purpose | Times it may be scored |
|---|---|---|---|---|
| Train | loans issued through 2016-12-31 | *To measure* | fitting parameters | unlimited |
| Validation | loans issued in 2017 | *To measure* | model selection, hyperparameters, early stopping, thresholds, calibration | unlimited |
| Test | loans issued in 2018 | *To measure* | final reported performance | **exactly once** |

> The test set is scored once, after every selection decision is frozen. If you
> look at it and then change anything, it has become a validation set and you
> must say so in the report.

### 2.3 Cross-validation scheme

Use a four-fold rolling-origin/forward-chaining scheme on training periods only.
The minimum training period is 12 issue-date periods, and each validation fold
contains only periods later than its training period. Plain shuffled K-fold is
prohibited because it places future observations in training. Fold results must
also be assessed for target-rate drift.

---

## 3. Controlling **overfitting**

| Mechanism | How it is applied | How it is detected |
|---|---|---|
| Regularisation | *TODO* | train/validation gap |
| Early stopping | *TODO* | validation curve turning up |
| Model capacity limits | *TODO* | learning curve |
| Cross-validated selection | *TODO* | variance across folds |

*TODO — State the train-validation gap you consider acceptable, **before** you
measure it.*

---

## 4. Controlling **underfitting**

*TODO — Underfitting is the one teams forget. How will you know the model is
too simple rather than the problem too hard? A baseline that barely beats the
trivial model is ambiguous: distinguish "weak features" from "weak model" by
checking whether a high-capacity model does better on the same features.*

| Signal | Threshold | Response |
|---|---|---|
| *TODO* | | |

---

## 5. Controlling **data leakage**

The brief caps the technical grade at 10/20 for uncaught leakage. Enumerate
every vector, state the control, and name the automated test that enforces it.

| # | Leakage vector | Present here? | Control | Automated guard |
|---|---|---|---|---|
| 1 | **Target leakage** — features recorded after the outcome | *TODO* | column blacklist from doc 01 §4 | `tests/test_leakage.py` |
| 2 | **Temporal leakage** — training on rows later than the test | *TODO* | out-of-time split | `tests/test_splits.py` |
| 3 | **Preprocessing leakage** — transformer fitted before the split | *TODO* | unfitted transformer inside the Pipeline | `tests/test_preprocessing.py` |
| 4 | **Group leakage** — the same entity in train and test | *TODO* | grouped splitter, or argue it is absent | `tests/test_splits.py` |
| 5 | **Selection leakage** — features chosen on the full dataset | *TODO* | selection inside the fold | `tests/test_preprocessing.py` |
| 6 | **Early-stopping leakage** — stopping epoch chosen on test | *TODO* | early stopping on validation only | code review + doc 07 |
| 7 | **Threshold / calibration leakage** — tuned on test | *TODO* | tuned on validation only | code review + doc 07 |
| 8 | **Duplicate leakage** — identical rows split across sets | *TODO* | deduplication before splitting | `tests/test_splits.py` |

*TODO — Mark each one present/absent **with evidence**. "Not applicable" without
a reason is not an answer; vectors 6 and 7 in particular are invisible in code
review and are where most groups lose the cap.*

---

## 6. Evaluation protocol summary

| Item | Decision |
|---|---|
| Primary metric | *TODO* |
| Secondary metrics | *TODO* |
| Uncertainty quantification | *TODO — bootstrap, repeated seeds, or both* |
| Number of seeds | *TODO* |
| Hyperparameter budget | *TODO — the SAME for every model family* |
| Decision rule for "model A beats model B" | *TODO* |

> The last row matters. Decide **now** what counts as a real difference.
> Without it, you will declare a winner on the third decimal of a single run,
> and the grader will ask whether the intervals overlap.

Full detail: `docs/07_EVALUATION_PROTOCOL.md`.

---

## 7. Sign-off

Frozen on *TODO date* by *TODO owner*. Any later change to this protocol is
logged below with its reason — silent changes are what make results
irreproducible.

| Date | Change | Reason |
|---|---|---|
| | | |
