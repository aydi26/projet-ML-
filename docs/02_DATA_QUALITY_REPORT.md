# 02 — Data Quality Report

> **Milestone 2 · Owner: Module 1**
> Covers *Step 2.1 — quality, statistical information, variables, imbalance,
> correlation and reduction*.
> Notebook: `notebooks/step2_standard_solutions/2.1_raw_data_analysis.ipynb`.

All full-file counts below were computed by chunked reads of the local
`accepted_2007_to_2018Q4.csv`. Cohort statistics use the configured filters:
36-month individual loans with status `Fully Paid`, `Charged Off` or `Default`.
Numeric summaries, outlier fences, correlations and tests use a deterministic,
approximately 10% per-chunk sample of that cohort; they are exploratory and
not model-evaluation results.

## 1. Dataset overview

| Metric | Measured value |
|---|---:|
| Raw rows × columns | 2,260,701 data lines × 151 (2,260,668 loans + 33 aggregate lines) |
| Local CSV size | 1,675,133,810 bytes (1.675 GB) |
| Cohort rows | 589,249 (1,004,500 before the maturity window) |
| Modelling candidates before point-in-time/cardinality review | 103 of 151 raw columns |
| Issue date range | June 2007–December 2018 |
| Missing or unparseable `issue_d` | 33 raw rows |
| Duplicate `id` values | 0 excess IDs in the full file |
| Exact duplicate rows | Not measured; the ID uniqueness check is not a full-row duplicate test |
| All-missing raw columns | `member_id` |
| Constant among observed raw values | `policy_code`, `hardship_type`, `deferral_term`, `hardship_length` |
| Memory | CSV on disk: 1.675 GB; a 200,000-row/151-column raw sample used about 574 MB in this environment (7.8 GiB RAM) |

The raw read is chunked. Do not load the complete CSV into memory just to repeat
these checks. The reported model-candidate count excludes configured metadata
and post-outcome leakage fields; final features still require manual timing,
cardinality and policy review.

### Cohort filtering

| Filter | Rows before | Rows after | Rows removed | Population effect / potential bias |
|---|---:|---:|---:|---|
| Drop non-loan aggregate lines | 2,260,701 | 2,260,668 | 33 | `Total amount funded in policy code 1: …` lines, one pair per source quarter. Not applications. This is also why `id` parses as mixed numeric/string. |
| Term is 36 months | 2,260,668 | 1,609,754 | 650,914 | Excludes 60-month loans; conclusions do not generalize to those products. |
| Application type is Individual | 1,609,754 | 1,539,983 | 69,771 | Excludes joint applications and their second-applicant attributes. |
| Status is terminal (`Fully Paid`, `Charged Off`, `Default`) | 1,539,983 | 1,004,500 | 535,483 | Excludes current, late, policy-excluded and missing-label records. Recent vintages are more likely to be unresolved, creating outcome-censoring/selection bias. |

The modelling cohort contains 506,564 `Fully Paid` rows and 82,685 positive
rows. `Default` does not occur at all inside the maturity window (all 40
`Default` rows are issued after 2015-12), so the positive class is exclusively
`Charged Off`.

## 2. Missing values

### 2.1 Extent

In the pre-window frame, 102 raw columns have at least one missing value; in the 589,249-loan modelling cohort 75 of the 112 retained columns do; 17
columns are entirely missing. Sixteen joint/second-applicant fields are
structurally absent in this individual-loan cohort, and `member_id` is all
missing in the raw snapshot. This is not evidence of random nonresponse.

The table below gives representative high-missingness and modelling-candidate
fields. The notebook displays the complete raw-column table sorted by cohort
missingness; a complete schema/missingness inventory is also maintained in
`docs/01_DATA_DICTIONARY.md`.

<details>
<summary>All raw columns with missing values, sorted by filtered-cohort missingness (150 rows)</summary>

| Column | Raw missing (%) | Cohort missing (%) |
|---|---:|---:|
| `annual_inc_joint` | 94.661 | 100.000 |
| `dti_joint` | 94.661 | 100.000 |
| `member_id` | 100.000 | 100.000 |
| `revol_bal_joint` | 95.222 | 100.000 |
| `sec_app_chargeoff_within_12_mths` | 95.222 | 100.000 |
| `sec_app_collections_12_mths_ex_med` | 95.222 | 100.000 |
| `sec_app_earliest_cr_line` | 95.222 | 100.000 |
| `sec_app_fico_range_high` | 95.222 | 100.000 |
| `sec_app_fico_range_low` | 95.222 | 100.000 |
| `sec_app_inq_last_6mths` | 95.222 | 100.000 |
| `sec_app_mort_acc` | 95.222 | 100.000 |
| `sec_app_mths_since_last_major_derog` | 98.410 | 100.000 |
| `sec_app_num_rev_accts` | 95.222 | 100.000 |
| `sec_app_open_acc` | 95.222 | 100.000 |
| `sec_app_open_act_il` | 95.222 | 100.000 |
| `sec_app_revol_util` | 95.303 | 100.000 |
| `verification_status_joint` | 94.881 | 100.000 |
| `next_pymnt_d` | 59.510 | 99.998 |
| `orig_projected_additional_accrued_interest` | 99.617 | 99.741 |
| `deferral_term` | 99.517 | 99.628 |
| `hardship_amount` | 99.517 | 99.628 |
| `hardship_dpd` | 99.517 | 99.628 |
| `hardship_end_date` | 99.517 | 99.628 |
| `hardship_last_payment_amount` | 99.517 | 99.628 |
| `hardship_length` | 99.517 | 99.628 |
| `hardship_loan_status` | 99.517 | 99.628 |
| `hardship_payoff_balance_amount` | 99.517 | 99.628 |
| `hardship_reason` | 99.517 | 99.628 |
| `hardship_start_date` | 99.517 | 99.628 |
| `hardship_status` | 99.517 | 99.628 |
| `hardship_type` | 99.517 | 99.628 |
| `payment_plan_start_date` | 99.517 | 99.628 |
| `debt_settlement_flag_date` | 98.485 | 97.977 |
| `settlement_amount` | 98.485 | 97.977 |
| `settlement_date` | 98.485 | 97.977 |
| `settlement_percentage` | 98.485 | 97.977 |
| `settlement_status` | 98.485 | 97.977 |
| `settlement_term` | 98.485 | 97.977 |
| `desc` | 94.424 | 90.556 |
| `mths_since_last_record` | 84.113 | 82.641 |
| `mths_since_recent_bc_dlq` | 77.012 | 76.056 |
| `mths_since_last_major_derog` | 74.310 | 73.241 |
| `mths_since_recent_revol_delinq` | 67.251 | 66.189 |
| `il_util` | 47.281 | 65.671 |
| `mths_since_rcnt_il` | 40.251 | 61.260 |
| `all_util` | 38.324 | 60.091 |
| `inq_fi` | 38.314 | 60.088 |
| `inq_last_12m` | 38.314 | 60.088 |
| `max_bal_bc` | 38.314 | 60.088 |
| `open_acc_6m` | 38.314 | 60.088 |
| `open_act_il` | 38.314 | 60.088 |
| `open_il_12m` | 38.314 | 60.088 |
| `open_il_24m` | 38.314 | 60.088 |
| `open_rv_12m` | 38.314 | 60.088 |
| `open_rv_24m` | 38.314 | 60.088 |
| `total_bal_il` | 38.314 | 60.088 |
| `total_cu_tl` | 38.314 | 60.088 |
| `mths_since_last_delinq` | 51.247 | 50.205 |
| `mths_since_recent_inq` | 13.070 | 13.428 |
| `num_tl_120dpd_2m` | 6.798 | 8.960 |
| `mo_sin_old_il_acct` | 6.153 | 8.385 |
| `emp_title` | 7.387 | 6.920 |
| `emp_length` | 6.500 | 6.334 |
| `pct_tl_nvr_dlq` | 3.117 | 5.153 |
| `avg_cur_bal` | 3.113 | 5.143 |
| `mo_sin_old_rev_tl_op` | 3.110 | 5.142 |
| `mo_sin_rcnt_rev_tl_op` | 3.110 | 5.142 |
| `num_rev_accts` | 3.110 | 5.142 |
| `mo_sin_rcnt_tl` | 3.110 | 5.141 |
| `num_accts_ever_120_pd` | 3.110 | 5.141 |
| `num_actv_bc_tl` | 3.110 | 5.141 |
| `num_actv_rev_tl` | 3.110 | 5.141 |
| `num_bc_tl` | 3.110 | 5.141 |
| `num_il_tl` | 3.110 | 5.141 |
| `num_op_rev_tl` | 3.110 | 5.141 |
| `num_rev_tl_bal_gt_0` | 3.110 | 5.141 |
| `num_tl_30dpd` | 3.110 | 5.141 |
| `num_tl_90g_dpd_24m` | 3.110 | 5.141 |
| `num_tl_op_past_12m` | 3.110 | 5.141 |
| `tot_coll_amt` | 3.110 | 5.141 |
| `tot_cur_bal` | 3.110 | 5.141 |
| `tot_hi_cred_lim` | 3.110 | 5.141 |
| `total_il_high_credit_limit` | 3.110 | 5.141 |
| `total_rev_hi_lim` | 3.110 | 5.141 |
| `bc_util` | 3.366 | 4.617 |
| `percent_bc_gt_75` | 3.336 | 4.595 |
| `bc_open_to_buy` | 3.316 | 4.557 |
| `mths_since_recent_bc` | 3.249 | 4.488 |
| `num_bc_sats` | 2.593 | 4.188 |
| `num_sats` | 2.593 | 4.188 |
| `acc_open_past_24mths` | 2.214 | 3.496 |
| `mort_acc` | 2.214 | 3.496 |
| `total_bal_ex_mort` | 2.214 | 3.496 |
| `total_bc_limit` | 2.214 | 3.496 |
| `title` | 1.033 | 1.201 |
| `last_pymnt_d` | 0.109 | 0.160 |
| `pub_rec_bankruptcies` | 0.062 | 0.069 |
| `revol_util` | 0.081 | 0.065 |
| `chargeoff_within_12_mths` | 0.008 | 0.006 |
| `collections_12_mths_ex_med` | 0.008 | 0.006 |
| `last_credit_pull_d` | 0.005 | 0.004 |
| `tax_liens` | 0.006 | 0.004 |
| `zip_code` | 0.002 | 0.000 |
| `acc_now_delinq` | 0.003 | 0.000 |
| `addr_state` | 0.001 | 0.000 |
| `annual_inc` | 0.002 | 0.000 |
| `application_type` | 0.001 | 0.000 |
| `collection_recovery_fee` | 0.001 | 0.000 |
| `debt_settlement_flag` | 0.001 | 0.000 |
| `delinq_2yrs` | 0.003 | 0.000 |
| `delinq_amnt` | 0.003 | 0.000 |
| `disbursement_method` | 0.001 | 0.000 |
| `dti` | 0.077 | 0.000 |
| `earliest_cr_line` | 0.003 | 0.000 |
| `fico_range_high` | 0.001 | 0.000 |
| `fico_range_low` | 0.001 | 0.000 |
| `funded_amnt` | 0.001 | 0.000 |
| `funded_amnt_inv` | 0.001 | 0.000 |
| `grade` | 0.001 | 0.000 |
| `hardship_flag` | 0.001 | 0.000 |
| `home_ownership` | 0.001 | 0.000 |
| `initial_list_status` | 0.001 | 0.000 |
| `inq_last_6mths` | 0.003 | 0.000 |
| `installment` | 0.001 | 0.000 |
| `int_rate` | 0.001 | 0.000 |
| `issue_d` | 0.001 | 0.000 |
| `last_fico_range_high` | 0.001 | 0.000 |
| `last_fico_range_low` | 0.001 | 0.000 |
| `last_pymnt_amnt` | 0.001 | 0.000 |
| `loan_amnt` | 0.001 | 0.000 |
| `loan_status` | 0.001 | 0.000 |
| `open_acc` | 0.003 | 0.000 |
| `out_prncp` | 0.001 | 0.000 |
| `out_prncp_inv` | 0.001 | 0.000 |
| `policy_code` | 0.001 | 0.000 |
| `pub_rec` | 0.003 | 0.000 |
| `purpose` | 0.001 | 0.000 |
| `pymnt_plan` | 0.001 | 0.000 |
| `recoveries` | 0.001 | 0.000 |
| `revol_bal` | 0.001 | 0.000 |
| `sub_grade` | 0.001 | 0.000 |
| `term` | 0.001 | 0.000 |
| `total_acc` | 0.003 | 0.000 |
| `total_pymnt` | 0.001 | 0.000 |
| `total_pymnt_inv` | 0.001 | 0.000 |
| `total_rec_int` | 0.001 | 0.000 |
| `total_rec_late_fee` | 0.001 | 0.000 |
| `total_rec_prncp` | 0.001 | 0.000 |
| `url` | 0.001 | 0.000 |
| `verification_status` | 0.001 | 0.000 |

</details>
The full missingness table and year plot are generated by the notebook:
`report/figures/missingness.png` and
`report/figures/missingness_by_year.png`.

### 2.2 Mechanism

The data do not establish MCAR. The evidence supports **structural missingness
and missingness related to observed variables/time (MAR-like)** for many fields:
second-applicant fields are absent by cohort design; event-history variables
are absent when an event is not recorded; and some fields appear only in later
vintages. Some mechanisms may be MNAR (for example self-reported employment or
description fields), but that cannot be proven from observed values alone.
Treat these classifications as hypotheses to test, not causal conclusions.

### 2.3 Is missingness associated with the target?

Rates below are computed across the full filtered cohort. Gaps are descriptive
associations; missingness itself may encode time, underwriting or data
collection processes. Do not infer a feature is safe merely because the gap is
large. Post-outcome fields are leakage and remain excluded.

| Column | Missing (%) | Target rate when missing (%) | Target rate when present (%) | Absolute gap (pp) | Action |
|---|---:|---:|---:|---:|---|
| `emp_length` | 5.989 | 20.52 | 13.62 | 6.90 | Candidate only after timing and missingness rationale review; consider indicator inside preprocessing. |
| `emp_title` | 6.920 | 23.22 | 15.37 | 7.84 | Exclude from initial model: high-cardinality/free-text and privacy concerns. |
| `title` | 1.201 | 24.40 | 15.81 | 8.59 | Exclude free text from initial model; investigate only with a documented need. |
| `all_util` | 60.091 | 13.85 | 19.02 | 5.17 | Review temporal availability; fit any imputation/indicator inside training folds. |
| `il_util` | 65.671 | 14.23 | 19.14 | 4.91 | Review temporal availability; fit preprocessing inside training folds. |
| `mths_since_recent_inq` | 13.428 | 11.67 | 16.57 | 4.90 | Candidate only after point-in-time and missingness review. |
| `desc` | 90.556 | 16.30 | 12.22 | 4.08 | Exclude from initial model: free text and time-structured availability. |
| `mths_since_last_record` | 82.641 | 15.36 | 18.55 | 3.19 | Candidate only if missingness meaning and availability are documented. |
| `mths_since_last_delinq` | 50.205 | 15.27 | 16.57 | 1.30 | Candidate only after point-in-time review; missing may mean no event. |

### 2.4 Structured missingness over time

Missingness is not stable over the full issue-date range. In the filtered
cohort, `desc` is 93.1% missing in 2014 and 100% missing from 2015 onward.
`all_util` is 100% missing through 2014, 94.8% in 2015, then observed in the
2016–2018 cohorts. `il_util` is 100% missing through 2014, 95.5% in 2015, and
13.7% in 2016. `mths_since_last_delinq` ranges from 2.4% missing in 2007 to
67.2% in 2009. These patterns warrant year-specific availability review before
including a feature in a temporal model.

## 3. Class imbalance

| Metric | Value |
|---|---:|
| Positive rate | 82,685 / 589,249 = 14.03% in the modelling cohort (159,871 / 1,004,500 = 15.915% before the maturity window) |
| Negative:positive ratio | 506,564:82,685 = 6.13:1 |
| Accuracy of always-negative predictor | 85.97% |
| Random-ranking average-precision reference | The prevalence of the block being scored: train 13.25%, validation 15.12%, test 14.70% |

Accuracy alone is misleading: the constant negative predictor obtains 85.97%
accuracy while identifying no defaults. Keep the original class distribution
for the initial analysis. Module 2 should compare class weighting and
validation-only threshold selection under the frozen protocol. Any resampling
must be fitted inside training folds, never before splitting.

## 4. Outliers

### 4.1 Detection

The notebook uses a deterministic cohort sample and the conventional
descriptive 1.5×IQR fences. A point outside a fence is an investigation flag,
not an error label or permission to remove it.

| Column | Sample IQR flags | Flagged (%) | Negative values | Assessment |
|---|---:|---:|---:|---|
| `revol_bal` | 6,415 / 100,447 | 6.386 | 0 | Long right tail is plausible; inspect against source definitions. |
| `annual_inc` | 4,812 / 100,447 | 4.791 | 0 | Long right tail may be genuine; verify extreme records and units. |
| `installment` | 4,222 / 100,447 | 4.203 | 0 | High values can reflect larger loans; inspect rather than delete. |
| `loan_amnt` | 3,977 / 100,447 | 3.959 | 0 | Values reach the product cap; tail is plausible. |
| `fico_range_low`, `fico_range_high` | 3,661 each / 100,447 | 3.645 each | 0 | Range is bounded by the score scale; verify source validity. |

These sample counts will vary slightly if the sampling implementation or seed
changes. No automatic clipping or dropping is performed. Any quantile-based
transformation must be fitted on training data inside the pipeline.
See `report/figures/outliers.png`.

### 4.2 Treatment

Investigate impossible values against source definitions. Retain plausible
extreme values initially; compare model-appropriate transformations using
validation data. Do not estimate winsorisation bounds or remove observations
using full-data statistics before the split.

## 5. Correlation analysis

### 5.1 Pairwise correlation

Pearson correlations on the deterministic cohort sample show:

| Pair | Pearson r |
|---|---:|
| `fico_range_low` / `fico_range_high` | 1.000 |
| `loan_amnt` / `installment` | 0.993 |
| `open_acc` / `total_acc` | 0.703 |
| `fico_range_low` / `revol_util` | -0.481 |

These are associations, not causal relationships. The near-duplicate FICO
range endpoints and the loan amount/installment relationship may create
redundancy for linear coefficients; compare feature variants on validation data
if interpretability matters. See `report/figures/correlation.png`.

### 5.2 Multicollinearity

VIF was calculated on the complete sample rows for a predeclared eight-feature
numeric subset (`loan_amnt`, `annual_inc`, `dti`, `int_rate`, `fico_range_low`,
`revol_bal`, `open_acc`, `total_acc`), standardized for numerical stability
(100,447 complete sample rows).
The maximum VIF was 2.07 (`open_acc`); none exceeded 10. The duplicated FICO
endpoint was intentionally not included alongside `fico_range_low` in this VIF
subset. This does not rule out collinearity elsewhere. Collinearity can make
linear-model coefficients unstable; it is not, by itself, evidence of poor
tree-ensemble prediction.

### 5.3 Association with the target

Exploratory associations use Mann–Whitney U for selected numeric fields and
chi-square with Cramér's V for selected categorical fields, computed on the
sample. The sample size makes small p-values easy to obtain, so effect sizes
matter more than significance alone. The largest observed effects in the
selected audit were `int_rate` (rank-biserial 0.332), `fico_range_low`
(-0.204), `grade` (Cramér's V 0.215), and `dti` (rank-biserial 0.138).
Chi-square expected counts are checked in the notebook; merge sparse levels
before interpreting if the assumption is not met. These are associations, not
causal effects, and must not be used for full-data feature selection.

## 6. Dimensionality reduction

No PCA or target-informed feature selection was performed on the full cohort.
The raw schema has 151 columns; after configured metadata and post-outcome
blacklists, 103 columns remain as candidates before point-in-time,
high-cardinality and privacy review. This is not yet a final feature set.
Unsupervised or supervised selection, if used, must be fitted within each
training fold. No performance cost is claimed here; it must be measured on
validation data under Module 2's protocol.

## 7. Summary of findings

- The 2.26-million-row snapshot is large and must be read in chunks; the
  filtered 36-month individual terminal-outcome cohort contains 1,004,500 loans,
  and 589,249 once restricted to vintages matured before the snapshot.
- The positive rate is 14.03% in the modelling cohort; an always-negative classifier already reaches
  85.97% accuracy, so accuracy alone is not an acceptable success metric.
- Missingness is often structural or time-dependent, and several apparently
  informative missingness indicators belong to post-outcome fields that must
  not enter the model.
- The selected numeric sample contains plausible heavy tails and strong
  redundancy pairs; do not delete or clip from full-data exploratory
  statistics.
- The resolved-outcome cohort may be censored/selected, especially in recent
  vintages; Module 2 must freeze an out-of-time protocol and report this
  limitation.
