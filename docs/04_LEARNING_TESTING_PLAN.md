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

The modelling cohort contains 36-month, individual loans with a resolved
terminal status. The filters, in the order applied, are:

| Filter | Rows before | Rows after | Rows removed |
|---|---:|---:|---:|
| Term is 36 months | 2,260,701 | 1,609,754 | 650,947 |
| Application type is Individual | 1,609,754 | 1,539,983 | 69,771 |
| Status is Fully Paid, Charged Off or Default | 1,539,983 | 1,004,500 | 535,483 |

Rows with unresolved statuses are excluded because censoring makes a default
label uncertain. This removes recent vintages and can bias the cohort toward
older loans. Conclusions are valid for 36-month, individual, Lending Club loans
with a resolved outcome, not for 60-month loans, joint applications, unresolved
loans or borrowers outside this historical population.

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
| Train | loans issued through 2016-12-31 | 2007–2016 period | fitting parameters | unlimited |
| Validation | loans issued in 2017 | 2017 period | model selection, hyperparameters, early stopping, thresholds, calibration | unlimited |
| Test | loans issued in 2018 | 2018 period | final reported performance | **exactly once** |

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
| Regularisation | tune penalties and capacity inside the 2017 validation protocol | train/validation PR-AUC gap |
| Early stopping | stop only against the validation fold, never on test | validation curve turning up |
| Model capacity limits | compare low-, medium- and high-capacity variants in advance | learning and validation curves |
| Cross-validated selection | select hyperparameters from four forward-chaining folds | variance across folds |

Before any model is fitted, we define a **train-validation PR-AUC gap above
0.05 absolute points** as a preliminary sign of overfitting requiring
regularisation or capacity reduction. A gap near zero with both results close
to the majority-class floor will instead indicate underfitting or weak
predictive signal.

---

## 4. Controlling **underfitting**

Underfitting is distinguished from weak predictive signal by holding the feature
set constant and comparing models of increasing capacity. A trivial or
linear baseline that remains at the positive prevalence is ambiguous; a later
high-capacity model must demonstrate whether better use of the same inputs is
possible.

| Signal | Threshold | Response |
|---|---|---|
| Baseline substantially below the best high-capacity model | improvement of at least 0.02 PR-AUC on rolling validation | investigate weak features and the reference model specification |
| Training and validation metrics both remain near the chance floor | training and validation PR-AUC no more than 0.02 above prevalence across folds | distinguish weak signal from weak model by adding a higher-capacity comparison on the same features |
| High variance across folds | 95% fold interval width above 0.05 PR-AUC | simplify or regularise the model before further tuning |

---

## 5. Controlling **data leakage**

The brief caps the technical grade at 10/20 for uncaught leakage. Enumerate
every vector, state the control, and name the automated test that enforces it.

| # | Leakage vector | Present here? | Control | Automated guard |
|---|---|---|---|---|
| 1 | **Target leakage** — features recorded after the outcome | Yes | payment, recovery, hardship and post-credit-pull columns are removed by `LEAKY_COLUMNS` | `tests/test_leakage.py` |
| 2 | **Temporal leakage** — training on rows later than the test | Yes | chronological train/validation/test boundaries by `issue_d` | `tests/test_splits.py` |
| 3 | **Preprocessing leakage** — transformer fitted before the split | Prevented | every fit transformation remains inside the training fold of the Pipeline | `tests/test_preprocessing.py` |
| 4 | **Group leakage** — the same entity in train and test | Potential | `id` is a loan identifier, not a stable borrower identifier; exact duplicate-loan or repeated-ID rows must not cross splits | `tests/test_splits.py` |
| 5 | **Selection leakage** — features chosen on the full dataset | Prevented | any feature, correlation or supervised selection must happen inside each training fold | `tests/test_preprocessing.py` |
| 6 | **Early-stopping leakage** — stopping epoch chosen on test | Prevented by protocol | deep-learning stopping reads validation only; test is never used for stopping | code review + `docs/07_EVALUATION_PROTOCOL.md` |
| 7 | **Threshold / calibration leakage** — tuned on test | Prevented by protocol | threshold and calibration are fitted on validation only | code review + `docs/07_EVALUATION_PROTOCOL.md` |
| 8 | **Duplicate leakage** — identical rows split across sets | Guarded | unique loan IDs and full-row duplicate checks are enforced before split assignment | `tests/test_splits.py` |

---

## 6. Evaluation protocol summary

| Item | Decision |
|---|---|
| Primary metric | PR-AUC (average precision) |
| Secondary metrics | ROC-AUC, recall, precision, F1 at the validation-selected threshold, Brier score and confusion matrix |
| Uncertainty quantification | 1,000 test-row bootstrap resamples plus repeated seeds |
| Number of seeds | 42, 43 and 44 |
| Hyperparameter budget | 30 trials per model family: baseline, v0.2, v0.3 and v0.4 |
| Decision rule for "model A beats model B" | the 95% bootstrap interval for the PR-AUC difference excludes zero and A improves over B in at least two of the three seeds |

> The last row matters. Decide **now** what counts as a real difference.
> Without it, you will declare a winner on the third decimal of a single run,
> and the grader will ask whether the intervals overlap.

Full detail: `docs/07_EVALUATION_PROTOCOL.md`.

---

## 7. Sign-off

Frozen on 2026-11-20 by Module 2 — C. Any later change to this protocol is
logged below with its reason — silent changes are what make results
irreproducible.

| Date | Change | Reason |
|---|---|---|
| | | |
