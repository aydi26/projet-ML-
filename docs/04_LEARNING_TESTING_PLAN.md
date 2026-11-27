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
| Drop non-loan aggregate lines | 2,260,701 | 2,260,668 | 33 |
| Term is 36 months | 2,260,668 | 1,609,754 | 650,914 |
| Application type is Individual | 1,609,754 | 1,539,983 | 69,771 |
| Status is Fully Paid, Charged Off or Default | 1,539,983 | 1,004,500 | 535,483 |
| **Issued 2012-01 … 2015-12 (matured before the snapshot)** | 1,004,500 | **589,249** | 415,251 |

The file carries 33 interleaved `Total amount funded in policy code 1: …`
aggregate lines, one pair per source quarter. They are not applications, so
2,260,701 data lines hold 2,260,668 loans; the 60-month term accounts for
650,914 of the removals, not 650,947.

Rows with unresolved statuses are excluded because censoring makes a default
label uncertain. **The maturity filter is what keeps that exclusion harmless.**
The snapshot stops in December 2018, so a 36-month loan issued after 2015-12
cannot have reached its term, and keeping only resolved loans outside the
window selects on speed of outcome rather than on risk. Measured share of each
vintage year's issuance that survives the resolved-status filter:

| Vintage | 2012-2015 | 2016 | 2017 | 2018 |
|---|---:|---:|---:|---:|
| Survives the filter | 99.9–100 % | 71.9 % | 40.6 % | **12.1 %** |
| Default rate among survivors | 12.3–14.9 % | 19.9 % | 19.8 % | 12.7 % |

Without the window the label would mean "defaulted within 36 months" in the
early vintages and "terminated within ≤ 12 months" at the end of the file, and
the 15.50 → 19.82 → 12.65 % prevalence path across the previous blocks was
produced by that filter rather than by the credit market.

Conclusions are valid for 36-month, individual Lending Club loans originated
between 2012 and 2015 with a resolved outcome — not for 60-month loans, joint
applications, unresolved loans, or 2016-2018 originations.

---

## 2. Construction of the sets

### 2.1 Splitting strategy

| Option | When it is correct | Verdict here |
|---|---|---|
| Random split | rows exchangeable, no time axis, no grouping | Rejected |
| Stratified random | as above, with rare classes | Rejected: would shuffle future vintages into training |
| Grouped split | repeated entities (same customer / patient / device) | Rejected as the primary split: no borrower identifier is approved for grouping |
| Out-of-time split | the data has a time axis and the process drifts | **Selected** |

The cohort spans January 2012–December 2015 using `issue_d`, and the quality
analysis reports changing annual default rates and year-dependent missingness.
A shuffled split would train on future vintages and overstate performance under
temporal drift. The frozen primary protocol is therefore an **out-of-time
split**:
`issue_d <= 2014-12-31` for train,
`2015-01-01 <= issue_d <= 2015-06-30` for validation, and
`issue_d >= 2015-07-01` for test.

The validation block is the six months immediately preceding the test block, so
hyperparameters are selected for the same forward horizon the test measures.

The population is restricted to 36-month individual loans with resolved terminal
outcomes issued inside the maturity window. Conclusions do not generalize to
60-month loans, joint applications, unresolved loans or 2016-2018 vintages.

### 2.2 The three sets

Measured on the 589,249-loan cohort:

| Set | Definition | Loans | Share | Default rate | Purpose | Times it may be scored |
|---|---|---:|---:|---:|---|---|
| Train | issued 2012-01 … 2014-12 | 306,462 | 52.0 % | 13.25 % | fitting parameters | unlimited |
| Validation | issued 2015-01 … 2015-06 | 120,790 | 20.5 % | 15.12 % | model selection, hyperparameters, early stopping, thresholds, calibration | unlimited |
| Test | issued 2015-07 … 2015-12 | 161,997 | 27.5 % | 14.70 % | final reported performance | **exactly once** |

Average precision has a different chance level in each block — it equals the
block's own prevalence (0.1325 / 0.1512 / 0.1470), so "better than chance" must
be read against the block being scored, not against a single cohort-wide
figure.

> The test set is scored once, after every selection decision is frozen. If you
> look at it and then change anything, it has become a validation set and you
> must say so in the report.

### 2.3 Cross-validation scheme

Use a four-fold rolling-origin/forward-chaining scheme **on the training block
only** — `rolling_origin_folds` refuses a frame without split labels, because
an untagged frame let fold 4 validate on the held-out vintages.

The training block spans 36 monthly periods (2012-01 … 2014-12). Folds use 12
initial training periods and a **fixed six-month validation window**, stepped
by six months, so all 36 periods are used exactly once and each fold measures
the same six-month-ahead horizon as the frozen protocol:

| Fold | Train periods | Validation periods |
|---|---|---|
| 1 | 2012-01 … 2012-12 | 2013-01 … 2013-06 |
| 2 | 2012-01 … 2013-06 | 2013-07 … 2013-12 |
| 3 | 2012-01 … 2013-12 | 2014-01 … 2014-06 |
| 4 | 2012-01 … 2014-06 | 2014-07 … 2014-12 |

Equal-width validation blocks matter: splitting "everything after the warm-up"
into four equal parts made fold 1 train on under a thousand loans and validate
across a regime change, so the fold-variance rule in section 4 fired on fold
geometry rather than on the model. Plain shuffled K-fold is prohibited because
it places future observations in training. Fold results must also be assessed
for target-rate drift.

Fold indices address `train_frame(df)`, not the full cohort frame.

---

## 3. Controlling **overfitting**

| Mechanism | How it is applied | How it is detected |
|---|---|---|
| Regularisation | tune penalties and capacity on the four forward-chaining folds within the training block; use 2015-H1 to score the refitted selection | train/validation PR-AUC gap |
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
| 2 | **Temporal leakage** — training on rows later than the test | Yes | chronological train/validation/test boundaries by `issue_d`, all inside the maturity window | `tests/test_splits.py::test_configured_boundaries_produce_the_frozen_blocks` |
| 3 | **Preprocessing leakage** — transformer fitted before the split | Prevented | every fit transformation remains inside the training fold of the Pipeline | `tests/test_preprocessing.py::test_preprocessor_is_returned_unfitted` |
| 4 | **Group leakage** — the same entity in train and test | **Cannot be checked** | `member_id` is 100 % empty and `id` is a loan key, so the snapshot carries no borrower identifier; a grouped split is impossible and repeat borrowers may appear in two splits | none possible — recorded as a limitation, not a control |
| 5 | **Selection leakage** — features chosen on the full dataset | Prevented | any feature, correlation or supervised selection must happen inside each training fold | `tests/test_preprocessing.py` (no dedicated test yet — open) |
| 6 | **Early-stopping leakage** — stopping epoch chosen on test | Prevented by protocol | deep-learning stopping reads validation only; test is never used for stopping | code review; `docs/07` section 2 is still empty, so section 6 below is the binding record |
| 7 | **Threshold / calibration leakage** — tuned on test | Prevented by protocol | threshold and calibration are fitted on validation only | code review; `docs/07` section 2 is still empty, so section 6 below is the binding record |
| 8 | **Duplicate leakage** — identical rows split across sets | **Executed on the cohort** (2026-11-25) | `assert_no_duplicate_rows_across_splits` compares the 111 borrower attributes, excluding `META_COLUMNS` and `split`; no duplicate row crosses a boundary. Running it on the six modelling features instead reports 32,308 crossing groups, which are different borrowers in the same income and FICO band, not duplicates | `tests/test_leakage.py` on fixtures + `scripts/run_baseline.py` on the cohort |

---

## 6. Evaluation protocol summary

| Item | Decision |
|---|---|
| Primary metric | PR-AUC (average precision) |
| Secondary metrics | ROC-AUC, recall, precision, F1 at the validation-selected threshold, Brier score and confusion matrix |
| Uncertainty quantification | 1,000 test-row bootstrap resamples plus repeated seeds |
| Number of seeds | 42, 43 and 44 |
| Hyperparameter budget | 30 trials per tuned family/component (see `docs/07_EVALUATION_PROTOCOL.md`); the Week-2 baseline (`C = 1`) is fixed and receives no search |
| Decision rule for "model A beats model B" | the 95% bootstrap interval for the PR-AUC difference excludes zero and A improves over B in at least two of the three seeds |

> The last row matters. Decide **now** what counts as a real difference.
> Without it, you will declare a winner on the third decimal of a single run,
> and the grader will ask whether the intervals overlap.

`docs/07_EVALUATION_PROTOCOL.md` records the detailed search and selection
protocol; this table is its frozen summary, and the two must remain consistent.

---

## 7. Sign-off

Frozen on 2026-11-20 by Module 2 — C. Any later change to this protocol is
logged below with its reason — silent changes are what make results
irreproducible.

| Date | Change | Reason |
|---|---|---|
| 2026-11-25 | Added a maturity window to the cohort (`issue_d` 2012-01…2015-12) and moved the boundaries from 2016/2017/2018 to 2014-12-31 / 2015-06-30. | The snapshot ends 2018-12, so a 36-month loan issued after 2015-12 cannot mature. Keeping only resolved loans outside the window left the test block holding 12.1 % of 2018 issuance (36,830 rows, 3.7 % of the cohort) and changed the meaning of the label between train and test. Measured survival rates and the resulting blocks are in sections 1 and 2.2. |
| 2026-11-25 | Rolling-origin folds now require split labels, use a fixed six-month validation window, and index `train_frame(df)`. | Without a `split` column the previous implementation let fold 4 validate on the held-out vintages; equal-split validation blocks also made fold 1 train on under a thousand loans. |
| 2026-11-25 | Guard table: vector 4 downgraded to "cannot be checked", vector 8 to "implemented, not yet executed". | `member_id` is 100 % empty so no borrower key exists, and the duplicate guard was vacuous while `id` was part of the comparison. |
| 2026-11-25 | Disclosure, no protocol change: the first Week-1 draft scored the lender's grade and interest rate on the test block (ROC-AUC 0.670 / 0.681), and some missingness and grade default rates were computed over the whole cohort. | Reports now use validation for the references and the training block for label statistics (`scripts/report_stats.py`). |
| 2026-11-27 | Clarified that regularisation is tuned on the four training-block folds and that the Week-2 baseline (`C = 1`) is fixed, not a 30-trial search family. | Aligns the frozen summary with the applied protocol in `docs/07_EVALUATION_PROTOCOL.md`: 2015-H1 scores the refitted selection, while the 30-trial budget applies to tuned families/components. |

No model had been fitted when the protocol changes above were made, so no
reported result depends on the superseded protocol.
