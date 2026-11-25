# 01: Data Dictionary

> **Milestone 2 - Owner: Module 1**
> Covers *Step 2.1 - define variables* and feeds the data-description report.

## 1. Point-in-time review standard

The local file has 151 raw columns. This inventory reports sample dtypes from the first 100,000 rows and exact missing counts computed from a full chunked scan. **A field name or association with the target does not prove that a value was available when the loan decision was made.** The Lending Club field dictionary gives explicit application, registration, or origination timing for only some fields and does not provide a row-level feature-timestamp audit. Fields without explicit timing evidence are marked *Unverified* and excluded from the default Lending Club feature set. Grey-zone fields also remain excluded unless their timing is checked and a sensitivity run is explicitly requested.

`id` is explicitly read as a string by the cohort loader because CSV chunks infer mixed numeric/string types. **Raw missing %** is over all 2,260,701 rows; **cohort missing %** is over the 1,004,500 rows of the *pre-maturity-window* frame and has not been re-measured on the 589,249-loan modelling cohort (docs/04 section 1). Re-run notebook 2.1 with the vintage filter before citing a cohort column.

## 2. Full raw-column inventory

| # | Column | Sample dtype | Raw missing % | Cohort missing % | Description / timing note | Available at decision? | Decision |
|---:|---|---|---:|---:|---|---|---|
| 1 | `id` | string | 0.000 | 0.000 | Identifier, target, cohort-filter, split, or administrative metadata; retain only for its documented non-feature role. | Target/cohort/split/identifier metadata | No; Exclude from features; use only for its documented cohort/label/split role |
| 2 | `member_id` | float64 | 100.000 | 100.000 | Identifier, target, cohort-filter, split, or administrative metadata; retain only for its documented non-feature role. | Target/cohort/split/identifier metadata | No; Exclude from features; use only for its documented cohort/label/split role |
| 3 | `loan_amnt` | float64 | 0.001 | 0.000 | The amount applied for; the source notes that the credit department may reduce it over time. | Application amount, but the recorded value may reflect a later reduction | Unverified; hold out until the value's decision-time state is established |
| 4 | `funded_amnt` | float64 | 0.001 | 0.000 | Committed at listing, before `issue_d`; equal to `loan_amnt` on 100% of sampled rows. Dropped as REDUNDANT with `loan_amnt`, not as leakage. | At origination | Yes, but excluded: redundant |
| 5 | `funded_amnt_inv` | float64 | 0.001 | 0.000 | Committed at listing, before `issue_d`; equal to `loan_amnt` on 100% of sampled rows. Dropped as REDUNDANT with `loan_amnt`, not as leakage. | At origination | Yes, but excluded: redundant |
| 6 | `term` | object | 0.001 | 0.000 | Identifier, target, cohort-filter, split, or administrative metadata; retain only for its documented non-feature role. | Target/cohort/split/identifier metadata | No; Exclude from features; use only for its documented cohort/label/split role |
| 7 | `int_rate` | float64 | 0.001 | 0.000 | Interest rate on the loan; a lender pricing output. | Contract term; exact decision-time sequence not specified | Grey zone; excluded by default; verify timing before sensitivity use |
| 8 | `installment` | float64 | 0.001 | 0.000 | Monthly payment owed if the loan originates. | Conditional loan term; exact decision-time sequence not specified | Grey zone; excluded by default; verify timing before sensitivity use |
| 9 | `grade` | object | 0.001 | 0.000 | Lending Club-assigned loan grade. | Underwriting output; exact decision-time sequence not specified | Grey zone; excluded by default; verify timing before sensitivity use |
| 10 | `sub_grade` | object | 0.001 | 0.000 | Lending Club-assigned loan subgrade. | Underwriting output; exact decision-time sequence not specified | Grey zone; excluded by default; verify timing before sensitivity use |
| 11 | `emp_title` | object | 7.387 | 6.920 | Job title supplied by the borrower when applying; free text/high cardinality. | Yes; supplied during application | No; exclude free text/high-cardinality employment detail |
| 12 | `emp_length` | object | 6.500 | 6.334 | Borrower employment tenure. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 13 | `home_ownership` | object | 0.001 | 0.000 | Ownership status provided during registration or obtained from the credit report. | Yes; registration/credit-report information | Include with documented socioeconomic-proxy caveat; not fairness-certified |
| 14 | `annual_inc` | float64 | 0.002 | 0.000 | Self-reported annual income provided during registration. | Yes; provided during registration | Include with documented income-proxy caveat; self-reported value |
| 15 | `verification_status` | object | 0.001 | 0.000 | Income verification category. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 16 | `issue_d` | object | 0.001 | 0.000 | Identifier, target, cohort-filter, split, or administrative metadata; retain only for its documented non-feature role. | Target/cohort/split/identifier metadata | No; Exclude from features; use only for its documented cohort/label/split role |
| 17 | `loan_status` | object | 0.001 | 0.000 | Identifier, target, cohort-filter, split, or administrative metadata; retain only for its documented non-feature role. | Target/cohort/split/identifier metadata | No; Exclude from features; use only for its documented cohort/label/split role |
| 18 | `pymnt_plan` | object | 0.001 | 0.000 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 19 | `url` | object | 0.001 | 0.000 | Identifier, target, cohort-filter, split, or administrative metadata; retain only for its documented non-feature role. | Target/cohort/split/identifier metadata | No; Exclude from features; use only for its documented cohort/label/split role |
| 20 | `desc` | object | 94.424 | 90.556 | Loan description provided by the borrower; free text. | Yes; borrower-provided loan description | No; exclude free text and sensitive narrative |
| 21 | `purpose` | object | 0.001 | 0.000 | Category provided by the borrower for the loan request. | Yes; supplied with the loan request | Include with a documented proxy-risk caveat; not fairness-certified |
| 22 | `title` | object | 1.033 | 1.201 | Loan title provided by the borrower; free text. | Yes; borrower-provided loan title | No; exclude free text |
| 23 | `zip_code` | object | 0.002 | 0.000 | First three ZIP-code digits provided in the loan application. | Yes; supplied in application | No; exclude geographic proxy/quasi-identifier |
| 24 | `addr_state` | object | 0.001 | 0.000 | State provided by the borrower in the loan application. | Yes; supplied in application | No; exclude geographic proxy |
| 25 | `dti` | float64 | 0.077 | 0.000 | Ratio of monthly debt payments (excluding mortgage and the requested loan) to self-reported monthly income. | Definition does not establish the recorded value's timestamp | Unverified; hold out pending point-in-time confirmation |
| 26 | `delinq_2yrs` | float64 | 0.003 | 0.000 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 27 | `earliest_cr_line` | object | 0.003 | 0.000 | Month of earliest reported credit line. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 28 | `fico_range_low` | float64 | 0.001 | 0.000 | Lower endpoint of the borrower's FICO range at loan origination. | Yes; explicitly defined at loan origination | Include with a documented credit-score proxy caveat; not fairness-certified |
| 29 | `fico_range_high` | float64 | 0.001 | 0.000 | Upper endpoint of the borrower's FICO range at loan origination. | Yes; explicitly defined at loan origination | Include with a documented credit-score proxy caveat; not fairness-certified |
| 30 | `inq_last_6mths` | float64 | 0.003 | 0.000 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 31 | `mths_since_last_delinq` | float64 | 51.247 | 50.205 | Months since the named credit-history event; confirm source timing and whether missing means no event. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 32 | `mths_since_last_record` | float64 | 84.113 | 82.641 | Months since the named credit-history event; confirm source timing and whether missing means no event. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 33 | `open_acc` | float64 | 0.003 | 0.000 | Number of open credit lines. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 34 | `pub_rec` | float64 | 0.003 | 0.000 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 35 | `revol_bal` | float64 | 0.001 | 0.000 | Revolving credit balance. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 36 | `revol_util` | float64 | 0.081 | 0.065 | Revolving-credit utilization. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 37 | `total_acc` | float64 | 0.003 | 0.000 | Number of total credit lines. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 38 | `initial_list_status` | object | 0.001 | 0.000 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 39 | `out_prncp` | float64 | 0.001 | 0.000 | Outstanding principal evolves after payments begin; not fixed at origination. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 40 | `out_prncp_inv` | float64 | 0.001 | 0.000 | Outstanding principal evolves after payments begin; not fixed at origination. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 41 | `total_pymnt` | float64 | 0.001 | 0.000 | Payment stream or payment timing observed after origination; reveals subsequent loan performance. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 42 | `total_pymnt_inv` | float64 | 0.001 | 0.000 | Payment stream or payment timing observed after origination; reveals subsequent loan performance. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 43 | `total_rec_prncp` | float64 | 0.001 | 0.000 | Payment stream or payment timing observed after origination; reveals subsequent loan performance. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 44 | `total_rec_int` | float64 | 0.001 | 0.000 | Payment stream or payment timing observed after origination; reveals subsequent loan performance. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 45 | `total_rec_late_fee` | float64 | 0.001 | 0.000 | Payment stream or payment timing observed after origination; reveals subsequent loan performance. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 46 | `recoveries` | float64 | 0.001 | 0.000 | Recovery/collection amount is observed after charge-off/default. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 47 | `collection_recovery_fee` | float64 | 0.001 | 0.000 | Recovery/collection amount is observed after charge-off/default. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 48 | `last_pymnt_d` | object | 0.109 | 0.160 | Payment stream or payment timing observed after origination; reveals subsequent loan performance. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 49 | `last_pymnt_amnt` | float64 | 0.001 | 0.000 | Payment stream or payment timing observed after origination; reveals subsequent loan performance. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 50 | `next_pymnt_d` | object | 59.510 | 99.998 | Payment stream or payment timing observed after origination; reveals subsequent loan performance. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 51 | `last_credit_pull_d` | object | 0.005 | 0.004 | Updated credit-pull/FICO information may be recorded after origination and after performance changes. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 52 | `last_fico_range_high` | float64 | 0.001 | 0.000 | Updated credit-pull/FICO information may be recorded after origination and after performance changes. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 53 | `last_fico_range_low` | float64 | 0.001 | 0.000 | Updated credit-pull/FICO information may be recorded after origination and after performance changes. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 54 | `collections_12_mths_ex_med` | float64 | 0.008 | 0.006 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 55 | `mths_since_last_major_derog` | float64 | 74.310 | 73.241 | Months since the named credit-history event; confirm source timing and whether missing means no event. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 56 | `policy_code` | float64 | 0.001 | 0.000 | Identifier, target, cohort-filter, split, or administrative metadata; retain only for its documented non-feature role. | Target/cohort/split/identifier metadata | No; Exclude from features; use only for its documented cohort/label/split role |
| 57 | `application_type` | object | 0.001 | 0.000 | Identifier, target, cohort-filter, split, or administrative metadata; retain only for its documented non-feature role. | Target/cohort/split/identifier metadata | No; Exclude from features; use only for its documented cohort/label/split role |
| 58 | `annual_inc_joint` | float64 | 94.661 | 100.000 | Second-applicant/joint-application field; all-missing for the selected individual-loan cohort. | Joint/second-applicant record; absent in selected cohort | No for this cohort; Exclude in the individual-loan cohort (all missing) |
| 59 | `dti_joint` | float64 | 94.661 | 100.000 | Second-applicant/joint-application field; all-missing for the selected individual-loan cohort. | Joint/second-applicant record; absent in selected cohort | No for this cohort; Exclude in the individual-loan cohort (all missing) |
| 60 | `verification_status_joint` | object | 94.881 | 100.000 | Second-applicant/joint-application field; all-missing for the selected individual-loan cohort. | Joint/second-applicant record; absent in selected cohort | No for this cohort; Exclude in the individual-loan cohort (all missing) |
| 61 | `acc_now_delinq` | float64 | 0.003 | 0.000 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 62 | `tot_coll_amt` | float64 | 3.110 | 5.141 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 63 | `tot_cur_bal` | float64 | 3.110 | 5.141 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 64 | `open_acc_6m` | float64 | 38.314 | 60.088 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 65 | `open_act_il` | float64 | 38.314 | 60.088 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 66 | `open_il_12m` | float64 | 38.314 | 60.088 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 67 | `open_il_24m` | float64 | 38.314 | 60.088 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 68 | `mths_since_rcnt_il` | float64 | 40.251 | 61.260 | Months since the named credit-history event; confirm source timing and whether missing means no event. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 69 | `total_bal_il` | float64 | 38.314 | 60.088 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 70 | `il_util` | float64 | 47.281 | 65.671 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 71 | `open_rv_12m` | float64 | 38.314 | 60.088 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 72 | `open_rv_24m` | float64 | 38.314 | 60.088 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 73 | `max_bal_bc` | float64 | 38.314 | 60.088 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 74 | `all_util` | float64 | 38.324 | 60.091 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 75 | `total_rev_hi_lim` | float64 | 3.110 | 5.141 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 76 | `inq_fi` | float64 | 38.314 | 60.088 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 77 | `total_cu_tl` | float64 | 38.314 | 60.088 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 78 | `inq_last_12m` | float64 | 38.314 | 60.088 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 79 | `acc_open_past_24mths` | float64 | 2.214 | 3.496 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 80 | `avg_cur_bal` | float64 | 3.113 | 5.143 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 81 | `bc_open_to_buy` | float64 | 3.316 | 4.557 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 82 | `bc_util` | float64 | 3.366 | 4.617 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 83 | `chargeoff_within_12_mths` | float64 | 0.008 | 0.006 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 84 | `delinq_amnt` | float64 | 0.003 | 0.000 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 85 | `mo_sin_old_il_acct` | float64 | 6.153 | 8.385 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 86 | `mo_sin_old_rev_tl_op` | float64 | 3.110 | 5.142 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 87 | `mo_sin_rcnt_rev_tl_op` | float64 | 3.110 | 5.142 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 88 | `mo_sin_rcnt_tl` | float64 | 3.110 | 5.141 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 89 | `mort_acc` | float64 | 2.214 | 3.496 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 90 | `mths_since_recent_bc` | float64 | 3.249 | 4.488 | Months since the named credit-history event; confirm source timing and whether missing means no event. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 91 | `mths_since_recent_bc_dlq` | float64 | 77.012 | 76.056 | Months since the named credit-history event; confirm source timing and whether missing means no event. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 92 | `mths_since_recent_inq` | float64 | 13.070 | 13.428 | Months since the named credit-history event; confirm source timing and whether missing means no event. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 93 | `mths_since_recent_revol_delinq` | float64 | 67.251 | 66.189 | Months since the named credit-history event; confirm source timing and whether missing means no event. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 94 | `num_accts_ever_120_pd` | float64 | 3.110 | 5.141 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 95 | `num_actv_bc_tl` | float64 | 3.110 | 5.141 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 96 | `num_actv_rev_tl` | float64 | 3.110 | 5.141 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 97 | `num_bc_sats` | float64 | 2.593 | 4.188 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 98 | `num_bc_tl` | float64 | 3.110 | 5.141 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 99 | `num_il_tl` | float64 | 3.110 | 5.141 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 100 | `num_op_rev_tl` | float64 | 3.110 | 5.141 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 101 | `num_rev_accts` | float64 | 3.110 | 5.142 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 102 | `num_rev_tl_bal_gt_0` | float64 | 3.110 | 5.141 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 103 | `num_sats` | float64 | 2.593 | 4.188 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 104 | `num_tl_120dpd_2m` | float64 | 6.798 | 8.960 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 105 | `num_tl_30dpd` | float64 | 3.110 | 5.141 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 106 | `num_tl_90g_dpd_24m` | float64 | 3.110 | 5.141 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 107 | `num_tl_op_past_12m` | float64 | 3.110 | 5.141 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 108 | `pct_tl_nvr_dlq` | float64 | 3.117 | 5.153 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 109 | `percent_bc_gt_75` | float64 | 3.336 | 4.595 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 110 | `pub_rec_bankruptcies` | float64 | 0.062 | 0.069 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 111 | `tax_liens` | float64 | 0.006 | 0.004 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 112 | `tot_hi_cred_lim` | float64 | 3.110 | 5.141 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 113 | `total_bal_ex_mort` | float64 | 2.214 | 3.496 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 114 | `total_bc_limit` | float64 | 2.214 | 3.496 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 115 | `total_il_high_credit_limit` | float64 | 3.110 | 5.141 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 116 | `revol_bal_joint` | float64 | 95.222 | 100.000 | Second-applicant/joint-application field; all-missing for the selected individual-loan cohort. | Joint/second-applicant record; absent in selected cohort | No for this cohort; Exclude in the individual-loan cohort (all missing) |
| 117 | `sec_app_fico_range_low` | float64 | 95.222 | 100.000 | Second-applicant/joint-application field; all-missing for the selected individual-loan cohort. | Joint/second-applicant record; absent in selected cohort | No for this cohort; Exclude in the individual-loan cohort (all missing) |
| 118 | `sec_app_fico_range_high` | float64 | 95.222 | 100.000 | Second-applicant/joint-application field; all-missing for the selected individual-loan cohort. | Joint/second-applicant record; absent in selected cohort | No for this cohort; Exclude in the individual-loan cohort (all missing) |
| 119 | `sec_app_earliest_cr_line` | float64 | 95.222 | 100.000 | Second-applicant/joint-application field; all-missing for the selected individual-loan cohort. | Joint/second-applicant record; absent in selected cohort | No for this cohort; Exclude in the individual-loan cohort (all missing) |
| 120 | `sec_app_inq_last_6mths` | float64 | 95.222 | 100.000 | Second-applicant/joint-application field; all-missing for the selected individual-loan cohort. | Joint/second-applicant record; absent in selected cohort | No for this cohort; Exclude in the individual-loan cohort (all missing) |
| 121 | `sec_app_mort_acc` | float64 | 95.222 | 100.000 | Second-applicant/joint-application field; all-missing for the selected individual-loan cohort. | Joint/second-applicant record; absent in selected cohort | No for this cohort; Exclude in the individual-loan cohort (all missing) |
| 122 | `sec_app_open_acc` | float64 | 95.222 | 100.000 | Second-applicant/joint-application field; all-missing for the selected individual-loan cohort. | Joint/second-applicant record; absent in selected cohort | No for this cohort; Exclude in the individual-loan cohort (all missing) |
| 123 | `sec_app_revol_util` | float64 | 95.303 | 100.000 | Second-applicant/joint-application field; all-missing for the selected individual-loan cohort. | Joint/second-applicant record; absent in selected cohort | No for this cohort; Exclude in the individual-loan cohort (all missing) |
| 124 | `sec_app_open_act_il` | float64 | 95.222 | 100.000 | Second-applicant/joint-application field; all-missing for the selected individual-loan cohort. | Joint/second-applicant record; absent in selected cohort | No for this cohort; Exclude in the individual-loan cohort (all missing) |
| 125 | `sec_app_num_rev_accts` | float64 | 95.222 | 100.000 | Second-applicant/joint-application field; all-missing for the selected individual-loan cohort. | Joint/second-applicant record; absent in selected cohort | No for this cohort; Exclude in the individual-loan cohort (all missing) |
| 126 | `sec_app_chargeoff_within_12_mths` | float64 | 95.222 | 100.000 | Second-applicant/joint-application field; all-missing for the selected individual-loan cohort. | Joint/second-applicant record; absent in selected cohort | No for this cohort; Exclude in the individual-loan cohort (all missing) |
| 127 | `sec_app_collections_12_mths_ex_med` | float64 | 95.222 | 100.000 | Second-applicant/joint-application field; all-missing for the selected individual-loan cohort. | Joint/second-applicant record; absent in selected cohort | No for this cohort; Exclude in the individual-loan cohort (all missing) |
| 128 | `sec_app_mths_since_last_major_derog` | float64 | 98.410 | 100.000 | Second-applicant/joint-application field; all-missing for the selected individual-loan cohort. | Joint/second-applicant record; absent in selected cohort | No for this cohort; Exclude in the individual-loan cohort (all missing) |
| 129 | `hardship_flag` | object | 0.001 | 0.000 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 130 | `hardship_type` | object | 99.517 | 99.628 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 131 | `hardship_reason` | object | 99.517 | 99.628 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 132 | `hardship_status` | object | 99.517 | 99.628 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 133 | `deferral_term` | float64 | 99.517 | 99.628 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 134 | `hardship_amount` | float64 | 99.517 | 99.628 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 135 | `hardship_start_date` | object | 99.517 | 99.628 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 136 | `hardship_end_date` | object | 99.517 | 99.628 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 137 | `payment_plan_start_date` | object | 99.517 | 99.628 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 138 | `hardship_length` | float64 | 99.517 | 99.628 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 139 | `hardship_dpd` | float64 | 99.517 | 99.628 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 140 | `hardship_loan_status` | object | 99.517 | 99.628 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 141 | `orig_projected_additional_accrued_interest` | float64 | 99.617 | 99.741 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 142 | `hardship_payoff_balance_amount` | float64 | 99.517 | 99.628 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 143 | `hardship_last_payment_amount` | float64 | 99.517 | 99.628 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 144 | `disbursement_method` | object | 0.001 | 0.000 | Consult the dataset field definition for exact meaning and unit; owner verification is still required. | Not verified against point-in-time source documentation | Unverified; Hold out until owner confirms meaning, timing, privacy and missingness behavior |
| 145 | `debt_settlement_flag` | object | 0.001 | 0.000 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 146 | `debt_settlement_flag_date` | object | 98.485 | 97.977 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 147 | `settlement_status` | object | 98.485 | 97.977 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 148 | `settlement_date` | object | 98.485 | 97.977 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 149 | `settlement_amount` | float64 | 98.485 | 97.977 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 150 | `settlement_percentage` | float64 | 98.485 | 97.977 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |
| 151 | `settlement_term` | float64 | 98.485 | 97.977 | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. | Post-origination / post-outcome per project blacklist | No; Exclude: leakage blacklist |

**Interpretation:** the feature selector admits only the documented origination allowlist and excludes all other Lending Club fields by default. Four underwriting outputs (`grade`, `sub_grade`, `int_rate`, `installment`) are an optional sensitivity set because they encode lender policy or loan terms. All remaining candidate fields are held out until their meaning and timing are established.

## 3. Target variable

| Field | Value |
|---|---|
| Name | `target` |
| Definition | `1` for `Charged Off` or `Default`; `0` for `Fully Paid`, after applying the 36-month and individual-application filters |
| Positive class | `Charged Off` or `Default` (82,685 observations, all `Charged Off`; the 40 `Default` rows in the file fall outside the 2012-01..2015-12 window) |
| Positive rate | 82,685 / 589,249 = 14.03% |
| Censoring / incomplete outcomes | In the selected 36-month individual rows, 535,483 / 1,539,983 do not have one of the selected terminal statuses; the maturity window then removes a further 415,251 resolved loans issued after 2015-12. These are excluded rather than labeled negative. This can select for loans that resolved sooner, especially in recent vintages. |

### 3.1 Label construction rule

```text
eligible = (term == " 36 months") AND (application_type == "Individual")
eligible = eligible AND (loan_status in {"Fully Paid", "Charged Off", "Default"})
target = 1 if loan_status in {"Charged Off", "Default"} else 0
```

### 3.2 Why rows were excluded

| Filter | Rows before | Rows after | Rows removed | Bias / scope effect |
|---|---:|---:|---:|---|
| Drop 33 non-loan aggregate lines | 2,260,701 | 2,260,668 | 33 |
| `term == " 36 months"` | 2,260,668 | 1,609,754 | 650,914 | Does not represent 60-month loans. |
| `application_type == "Individual"` | 1,609,754 | 1,539,983 | 69,771 | Excludes joint applicants. |
| Terminal status in the target definition | 1,539,983 | 1,004,500 | 535,483 | Excludes Current/Late/unresolved outcomes; resolution times vary by vintage. |

## 4. Configured columns excluded for leakage

The project blacklist has 38 entries and **every one of them occurs in this raw schema**, asserted by `tests/test_leakage.py::test_blacklist_names_exist_in_the_raw_schema` — a misspelled entry protects nothing. The synthetic test name `recovery_amount` now lives in `FIXTURE_LEAKY_COLUMNS`, and `funded_amnt`/`funded_amnt_inv` moved to `REDUNDANT_COLUMNS` because they are known at origination and merely duplicate `loan_amnt`. Their exclusion is a project point-in-time rule; challenge it only with field-definition evidence, not because a column improves a score.

| Column | Why it is excluded |
|---|---|

| `recoveries` | Recovery/collection amount is observed after charge-off/default. |
| `collection_recovery_fee` | Recovery/collection amount is observed after charge-off/default. |
| `total_pymnt` | Payment stream or payment timing observed after origination; reveals subsequent loan performance. |
| `total_pymnt_inv` | Payment stream or payment timing observed after origination; reveals subsequent loan performance. |
| `total_rec_prncp` | Payment stream or payment timing observed after origination; reveals subsequent loan performance. |
| `total_rec_int` | Payment stream or payment timing observed after origination; reveals subsequent loan performance. |
| `total_rec_late_fee` | Payment stream or payment timing observed after origination; reveals subsequent loan performance. |
| `last_pymnt_d` | Payment stream or payment timing observed after origination; reveals subsequent loan performance. |
| `last_pymnt_amnt` | Payment stream or payment timing observed after origination; reveals subsequent loan performance. |
| `next_pymnt_d` | Payment stream or payment timing observed after origination; reveals subsequent loan performance. |
| `last_credit_pull_d` | Updated credit-pull/FICO information may be recorded after origination and after performance changes. |
| `last_fico_range_high` | Updated credit-pull/FICO information may be recorded after origination and after performance changes. |
| `last_fico_range_low` | Updated credit-pull/FICO information may be recorded after origination and after performance changes. |
| `out_prncp` | Outstanding principal evolves after payments begin; not fixed at origination. |
| `out_prncp_inv` | Outstanding principal evolves after payments begin; not fixed at origination. |


| `debt_settlement_flag` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `debt_settlement_flag_date` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `settlement_status` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `settlement_date` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `settlement_amount` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `settlement_percentage` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `settlement_term` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `hardship_flag` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `hardship_type` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `hardship_reason` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `hardship_status` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `deferral_term` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `hardship_amount` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `hardship_start_date` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `hardship_end_date` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `payment_plan_start_date` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `hardship_length` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `hardship_dpd` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `hardship_loan_status` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `orig_projected_additional_accrued_interest` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `hardship_payoff_balance_amount` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `hardship_last_payment_amount` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |
| `pymnt_plan` | Hardship, settlement, or payment-plan information arises after origination and may follow distress/outcome. |

## 5. Grey-zone columns

| Column | Argument for including | Argument against | Decision |
|---|---|---|---|
| `grade` | Lending Club assigns the loan grade. | Encodes the lender underwriting scorecard; can make the model reproduce existing policy rather than add independent evidence. | Optional sensitivity only after timing check; excluded by default. |
| `sub_grade` | Lending Club assigns the loan subgrade. | Same policy-dependence concern as `grade`. | Optional sensitivity only after timing check; excluded by default. |
| `int_rate` | Interest rate on the loan. | A lender pricing/underwriting decision, potentially a mediator or policy proxy. | Optional sensitivity only after timing check; excluded by default. |
| `installment` | Monthly payment owed if the loan originates. | Reflects amount and rate and may encode the lender's offer. | Optional sensitivity only after timing check; excluded by default. |

## 6. Derived features

All transformations below are row-wise functions in `src/features/engineering.py`; they do not estimate statistics across rows. The derived features still require valid, point-in-time input columns. Missingness indicators are row-wise, while imputers, scalers and encoders are fitted transformations and belong inside the training pipeline.

The allowlisted inputs include financial and credit-score attributes that can
act as proxies for protected or socioeconomic characteristics. The project
data has no protected-group labels for a quantitative disparate-impact audit;
these features are retained only for an offline class analysis, and no fairness
or deployment claim is made. Geographic and free-text fields remain excluded.

| Feature / transformation | Formula / rule | Inputs | Row-wise? | Rationale / caveat |
|---|---|---|---|---|
| Percentage parsing | Strip `%` if present, convert numeric, divide by 100 | `int_rate`, `revol_util`, `ratio_pct` | Yes | Normalize percent representation; verify source encoding before use. |
| `emp_length_num` | `< 1 year` maps to 0.5; `10+ years` maps to 10; parse years | `emp_length` | Yes | Convert ordinal text to numeric; input timing remains to be verified. |
| `credit_history_months` | `(issue_year - earliest_year) * 12 + issue_month - earliest_month` | `issue_d`, `earliest_cr_line` | Yes | Duration as of issue; `issue_d` is split metadata and must not itself become a predictor. |
| `loan_to_income` | `loan_amnt / (max(annual_inc, 0) + 1)` | `loan_amnt`, `annual_inc` | Yes | Scale loan size by reported income; input timing must be confirmed. |
| `installment_to_monthly_inc` | `installment / (max(annual_inc, 0) / 12 + 1)` | `installment`, `annual_inc` | Yes | Relative scheduled payment; inherits grey-zone/timing concerns of inputs. |
| `fico_mean` | `(fico_range_low + fico_range_high) / 2` | FICO range endpoints | Yes | Single representative score; verify values are the origination-time FICO range. |
| `open_to_total_acc` | `open_acc / total_acc` (`NaN` if denominator is zero) | `open_acc`, `total_acc` | Yes | Credit-line proportion; row-level ratio, not a population statistic. |
| Missingness indicators | `1` if source value is missing, else `0` | `mths_since_last_delinq`, `mths_since_last_record`, `sparse` when present | Yes | May preserve informative missingness; assess temporal stability and fit imputation in-fold. |

## 7. Source and completion notes

- Dataset: [Kaggle: All Lending Club loan data](https://www.kaggle.com/datasets/wordsforthewise/lending-club), version 3 metadata dated 2019-04-10; listing metadata identifies CC0 1.0. Review original-source terms before redistribution.
- Field definitions: [Lending Club Data Dictionary](https://resources.lendingclub.com/LCDataDictionary.xlsx), accessed 2026-11-21. The dictionary supports the explicit timing classifications above but does not establish a timestamp for every snapshot value.
- The notebook's source-field profile is generated with `src.data.loading.profile_raw()`; exact raw/cohort missingness is calculated in the chunked 2.1 analysis.
- **Remaining review:** confirm whether any *Unverified* field has additional source evidence tied to the project's exact underwriting timestamp. Until then, the feature selector holds those columns out and Module 2 should use only the allowlisted fields (plus separately labeled sensitivity runs).
