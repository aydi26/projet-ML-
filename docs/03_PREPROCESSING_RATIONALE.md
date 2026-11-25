# 03 — Preprocessing Rationale

> **Milestone 2 · Owner: Module 1**
> Covers *Step 2.1 — propose preprocessing with justifications* and the
> AutoML v0.1 data-preparation stage.
> Notebook: `notebooks/step2_standard_solutions/2.2_preprocessing.ipynb`.

The preprocessing builder and feature engineering implementation are in
`src/features/preprocessing.py` and `src/features/engineering.py`.
The 2.2 notebook checks the row-wise contract and verifies that the preprocessor
is unfitted when constructed.

## 1. The non-negotiable rule

Any transformation that estimates a statistic or vocabulary across rows—an
imputation value, scaling mean/variance, encoder vocabulary, selection
threshold, or resampling neighbourhood—must be fitted inside the model pipeline
on the training fold only. The preprocessing builder returns an **unfitted**
`ColumnTransformer`. Never fit a transformer on the complete cohort before the
split.

There is exactly one cross-row statistic computed **outside** the pipeline, and
it is declared here rather than hidden. `select_feature_columns` decides whether
a categorical column is modelled at all by evaluating
`df[col].nunique(dropna=True) <= max_cardinality` (default 60), which counts
distinct values over whichever rows it is handed. No transformer is involved, so
the rule that keeps it honest is procedural: **the selector must be called on the
training block only.** `scripts/run_baseline.py` does exactly that
(`select_feature_columns(frames["train"])`, with the reason in the comment above
the call). On the current cohort the threshold is not binding—the widest selected
categorical is `purpose` with 13 levels in the training block (14 in the full
cohort), `home_ownership` has 6, and the grey-zone `sub_grade` 35—but the call
site must not drift, because a non-binding threshold evaluated on the tagged
frame would still be a modelling decision taken with held-out rows visible.

The available-at-decision review in `docs/01_DATA_DICTIONARY.md` remains a
precondition: unverified fields must be held out until the owner confirms
their timing and meaning. Preprocessing cannot make a leaky or unavailable
feature safe.

For Lending Club frames, `select_feature_columns` enforces the explicit
`ORIGINATION_COLUMNS` allowlist in `src/config.py`. Fields outside that list
are excluded even when their dtype and cardinality otherwise make them
model-ready. `grade`, `sub_grade`, `int_rate` and `installment` are excluded by
default and can be added only with `include_grey_zone=True` for a separately
reported sensitivity run after their timing is checked. The allowlisted financial
and credit-score attributes may proxy for protected or socioeconomic
characteristics; the dataset has no protected-group labels for a quantitative
fairness audit, so the results are not fairness-certified or suitable for
deployment.

`revol_util`, `dti` and the remaining bureau-history fields appear in neither
`ORIGINATION_COLUMNS` nor `GREY_ZONE_COLUMNS`, so `select_feature_columns`
removes them from every Lending Club frame on **both** paths—default and
`include_grey_zone=True`. Measured on the cached cohort, the selector returns
`annual_inc`, `fico_range_low`, `fico_range_high`, `fico_mean` (numeric) and
`home_ownership`, `purpose` (categorical); with the grey zone opted in it adds
`int_rate`, `installment`, `installment_to_monthly_inc`, `grade` and `sub_grade`,
and still not `revol_util`. The only way a bureau field reaches a model today is
the hard-coded `EXTENDED_NUMERIC` / `EXTENDED_CATEGORICAL` lists in
`scripts/run_baseline.py --extended`, which bypass the selector deliberately and
are reported as an unapproved sensitivity run, never as the baseline.

### 1.1 Cleaning decisions inherited from the cohort build

These are preconditions, not preprocessing steps. One is a row filter inside
`build_cohort`; the rest are column-level facts measured on the cached cohort
(589,249 rows × 112 columns) whose consequence is enforced downstream by the
`select_feature_columns` allowlist and `META_COLUMNS`, not by a drop at read
time. `build_cohort` itself only drops the leakage blacklist and the two
redundant funded-amount columns when choosing `usecols`, so every column below
is still in `data/interim/cohort.parquet` and must stay out of the feature set
by rule.

| Decision | Measured fact | Why |
|---|---|---|
| 33 non-loan aggregate lines dropped | Explicit row filter in `build_cohort`: `chunk["id"].str.fullmatch(r"\d+")`, recorded in `filter_audit()` as step 0, 2,260,701 → 2,260,668 lines | They are per-quarter `Total amount funded in policy code 1: …` summary lines, not applications; they are also the reason `id` parses as mixed numeric/string. |
| 17 all-empty columns excluded | 100% missing over all 589,249 rows: the 4 joint fields (`annual_inc_joint`, `dti_joint`, `revol_bal_joint`, `verification_status_joint`), the 12 `sec_app_*` fields, and `member_id` | The `application_type == "Individual"` filter makes second-applicant attributes structurally absent, so no imputation can recover information that was never collected; `member_id` is empty in the raw snapshot and is a pure identifier (`META_COLUMNS`). |
| 14 December-2015-only columns excluded | `all_util`, `il_util`, `inq_fi`, `inq_last_12m`, `max_bal_bc`, `mths_since_rcnt_il`, `open_acc_6m`, `open_act_il`, `open_il_12m`, `open_il_24m`, `open_rv_12m`, `open_rv_24m`, `total_bal_il`, `total_cu_tl`—each observed on at most 2.52% of the cohort, and every observed row issued in 2015-12 | Collection starts in the final month of the maturity window, so these fields are entirely absent from the training block (2012-01..2014-12) and the validation block (2015-01..2015-06) and appear only in the last month of the test block. A fitted statistic would be estimated from no training rows at all, and the column would act as a date marker rather than a borrower attribute. |
| `desc` excluded (discontinued April 2014) | 3,020 non-null rows in March 2014, 32 in April 2014, 46 in the whole remainder of the cohort (0.012% of post-April-2014 rows); `desc` is in the explicit exclusion set of `select_feature_columns` | Its availability is a property of the platform's intake form, not of the borrower, so presence encodes the vintage. It is also free text, which the one-hot cardinality and privacy rules bar independently. |
| 4 constant columns excluded | Single observed value across the cohort: `term` (" 36 months"), `application_type` ("Individual"), `policy_code` (1.0), `disbursement_method` ("Cash") | Zero variance carries zero information and would only add an encoded column. The first three are in `META_COLUMNS` (two of them constant by construction of the cohort filters); `disbursement_method` is constant in this vintage window and is kept out by the origination allowlist. |

## 2. Row-wise vs. fitted transformations

| Transformation | Kind | Why / where |
|---|---|---|
| Parse `int_rate`, `revol_util`, `ratio_pct` when present | Row-wise | `_parse_pct` branches on dtype and the two branches do **not** agree. Text column: strip `%`, convert to numeric, divide by 100. Already-numeric column: `astype(float)` only, **no division**. In the cached cohort both `int_rate` and `revol_util` are `float64`, so neither is rescaled—measured over the 589,249 rows, `int_rate` spans 5.32 to 28.99 and `revol_util` 0.00 to 892.30. **The scale the model sees is percentage points, not fractions**: a grey-zone run feeds `int_rate = 13.99` for a 13.99% loan. The toy fixture's `ratio_pct` is text, so it is the one column that does come out in 0–1. Neither branch consults another row. `revol_util` is parsed if present but is never selected (section 1). |
| Parse `emp_length` to numeric years | Row-wise | Map `< 1 year` to 0.5 and `10+ years` to 10, then parse the number. The field is currently unverified and held out. |
| Credit-history length in months | Row-wise | Difference between the issue month and earliest credit-line month; issue date remains split metadata, not a model feature. `earliest_cr_line` timing is unverified, so the derived feature is held out. |
| Loan-to-income ratio | Row-wise | `loan_amnt / (max(annual_inc, 0) + 1)`. `loan_amnt` timing is unverified, so the derived feature is held out. |
| Installment-to-monthly-income ratio | Row-wise | `installment / (max(annual_inc, 0) / 12 + 1)`. Available only in the opt-in grey-zone sensitivity set. |
| FICO midpoint | Row-wise | Mean of `fico_range_low` and `fico_range_high`; both source definitions refer to the range at loan origination. Admitted through the `allowed_derived` set of `select_feature_columns`, which is the allowlist for engineered columns. |
| Open-to-total-account ratio | Row-wise | `open_acc / total_acc`; zero denominator becomes missing. Both inputs are currently unverified, so the derived feature is held out. |
| Missingness indicators | Row-wise | Boolean missingness for selected sparse fields; the current Lending Club sparse-history indicators are held out with their unverified inputs. |
| Numeric median imputation | Fitted | `SimpleImputer(strategy="median", add_indicator=True)`; the median is estimated on the training fold. **On the approved feature set it never fires**: `annual_inc`, `fico_range_low`, `fico_range_high` and `fico_mean` have zero missing values in all 306,462 training rows, so no median is used and no indicator column is produced. |
| Categorical imputation | Fitted | Constant `"MISSING"` is applied by a fitted `SimpleImputer`. Also inactive on the approved set: `home_ownership` and `purpose` have no missing values in the cohort. |
| One-hot vocabulary | Fitted | `OneHotEncoder(handle_unknown="ignore")` learns categories from training rows only. |
| Numeric standardization | Fitted | `StandardScaler` learns training-fold means and scales; disable for scale-insensitive tree models. |
| Feature selection or resampling, if evaluated | Fitted | Must be inside each training fold; not performed on the full cohort. The cardinality cut is the declared exception in section 1. |

`engineer_features` is intended to be a pure row-wise transformation.
`tests/test_preprocessing.py::test_engineering_is_row_wise` and the matching
cell in notebook 2.2 both check it the same way: engineer the whole frame, then
engineer two `.iloc` halves and concatenate, then `assert_frame_equal(...,
check_dtype=False)`. Be precise about what that proves.

- **It proves** that no output value depends on which other rows share the
  batch: no mean, quantile, vocabulary or whole-column date-format inference
  leaks across the slice boundary. That is the property the module contract
  needs, and it is the check that must keep passing.
- **It does not prove** that the dtype-dependent branches agree. `.iloc`
  preserves dtype, so both halves and the whole frame always enter the same
  branch of `_parse_pct`—text in the toy fixture, `float64` in the cohort
  demo—and the comparison can never put the two branches side by side. They
  disagree by a factor of 100: `int_rate = [13.99]` returns `13.99`, while
  `int_rate = ["13.99%"]` returns `0.1399`. The same gap exists in
  `engineer_features` for `issue_d`, where a datetime column is used as-is and a
  text column is parsed with an explicit `%b-%Y`. Mixing dtypes across batches
  is therefore outside what the test covers; `check_dtype=False` also means a
  dtype change alone would not fail it.

## 3. Missing-value handling

| Field group | Observed pattern | Strategy | Justification | Indicator |
|---|---|---|---|---|
| Numeric candidate fields | Several fields are skewed; many have meaningful tails. | Median imputation, fitted in the training fold. | Less sensitive to skew and extreme values than the mean. | `SimpleImputer(add_indicator=True)` is configured, but it emits an indicator only for columns that are missing *during fit*. **On the approved feature set that is none of them, so zero indicator columns are produced**—the setting is a guard for future features, not active handling. |
| Categorical candidate fields | Missingness may be structural or informative. | Impute a literal `"MISSING"` category, then one-hot encode. | Preserves a distinct missing category without estimating a statistic. | The missing category would be represented by its encoded column; on the approved set `home_ownership` and `purpose` are complete, so no `MISSING` level is ever created. |
| Joint/second-applicant fields | All missing in the individual-loan cohort (16 columns, section 1.1). | Exclude. | No information is available in this population. | Not applicable. |
| Sparse history/event fields | Missingness may mean “no event,” sparse bureau coverage, or a changing source process. | Do not assume MCAR; use only after data-dictionary and time-stability review. | Missingness has different target rates and may drift by issue year. | Add only when the field passes availability review; fit all learned handling inside folds. |

No claim of MCAR is made. The quality report finds structural and time-related
patterns; MNAR cannot be established from the observed data alone.

## 4. Encoding of categorical variables

| Variable type | Current treatment | Reason / caveat |
|---|---|---|
| Nominal, low-cardinality categories | One-hot encoding after constant imputation. | Avoids imposing an arbitrary numeric order. |
| `emp_length` | Parser exists, but raw and derived values are excluded by feature selection. | Timing is unverified; its numeric tenure form is not in the current allowlist. |
| `grade`, `sub_grade` | One-hot only in the opt-in grey-zone sensitivity run. | These are ordered lender underwriting outputs, but treating them as neutral borrower traits would be misleading. Compare models with and without the scorecard variables. |
| Unseen categories | `handle_unknown="ignore"`. | Later-only categories do not crash transform and are not learned from validation/test. |
| High-cardinality categorical fields | `select_feature_columns` excludes categoricals with more than 60 observed levels, counted on the frame it is given (section 1). Its explicit exclusion set is `earliest_cr_line`, `emp_length`, `title`, `desc`, `zip_code`, `addr_state`, `emp_title`. | Avoids unbounded one-hot expansion and limits free-text/geographic proxy risks. The 60-level cutoff is a project rule, not a statistically optimized threshold, and on the current cohort nothing is actually removed by it. |
| Target/mean encoding | Not used. | It uses labels and would require inner cross-fitting inside each training fold. |

## 5. Scaling

| Model family | Scaling choice | Why |
|---|---|---|
| Linear / regularized models | `StandardScaler` after numeric imputation. | Puts features on comparable scales for regularization and optimization. The only wired caller today is `build_baseline`, with `scale=True`. |
| Tree ensembles | Use `build_preprocessor(..., scale=False)` where supported by the model pipeline. | Axis-aligned tree splits are generally insensitive to monotone rescaling. The `scale=False` path is implemented but has no caller yet—`src/models/classical.py` and `src/automl/` are still `NotImplementedError` stubs. |
| Neural network | Standardize numeric inputs. | Improves gradient conditioning; exact implementation belongs to Module 4. |

Scaling is per model family, not a global preprocessing rule. One consequence of
the percentage-parsing behaviour in section 2 is worth stating here: because the
scaled path standardizes every numeric column on the training fold, the
percentage-point units of `int_rate` are immaterial to the linear baseline, but
they are not immaterial to an unscaled consumer, to any coefficient read as
"per unit", or to a frame that arrives with those columns as text.

## 6. Imbalance handling

The filtered cohort has a **14.03% positive rate** (82,685 positives in 589,249
loans). The older 15.915% figure was measured before the 2012-01..2015-12
maturity window was added to the cohort filters, i.e. on the 1,004,500-row
pre-window frame, and no longer describes the population the model is fitted on.
The block rates differ and must not be averaged away: train 13.25%, validation
15.12%, test 14.70% (`src/config.py`, split comment).

This module does not resample or change the class distribution during
preprocessing. Keep the validation/test distribution unchanged. Module 2 owns
the model comparison and should evaluate class weighting and a decision
threshold selected on validation data. If over/undersampling or SMOTE is tested,
place the sampler inside the cross-validation training pipeline; never resample
before splitting.

`build_resampling_pipeline(numeric, categorical, strategy)` in
`src/features/preprocessing.py` is **unused scaffolding, not the in-fold
resampling path**. Two things are true of it as it stands: nothing in `src/`,
`scripts/`, `tests/` or `notebooks/` calls it, and the `imblearn.Pipeline` it
returns ends on the sampler, so it has no final estimator—it exposes
`fit`/`fit_resample` but no `predict` or `transform` and cannot score anything.
It also hard-codes `scale=True`. Using it means appending an estimator step and
passing the result to the cross-validator, at which point the sampler is fitted
per training fold as required; until that is done, no reported result involves
resampling.

## 7. Final preprocessing specification

The table describes the current implementation in
`src/features/preprocessing.py`. The feature list must first pass the
point-in-time review and leakage guard.

The shape is two parallel branches, not one numbered chain. `engineer_features`
runs before the estimator pipeline, and `build_preprocessor` then returns a
single `ColumnTransformer` holding two sibling entries, `"num"` and `"cat"`.
Each is an sklearn `Pipeline` over its own disjoint list of columns; the two are
executed on the same rows independently and their outputs are concatenated in
declaration order (numeric block, then one-hot block). Nothing in the `"cat"`
branch ever sees the output of the `"num"` branch, so there is no step 4 that
follows a step 3; the only ordering is *within* a branch—impute then scale,
impute then encode. `remainder="drop"` is a constructor argument of that one
transformer, not a final step.

| Stage | Applies to | Transformer / operation | Fitted on |
|---|---|---|---|
| Before the pipeline | Candidate input frame | `engineer_features`: row-wise parsing, ratios, credit-history duration, missingness indicators | No fit; each row independently |
| `ColumnTransformer` entry `"num"` | Numeric selected columns | `Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)), ("scaler", StandardScaler())])`; the scaler step exists only when `scale=True` | Training fold only |
| `ColumnTransformer` entry `"cat"` — parallel to `"num"` | Categorical selected columns | `Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")), ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])` | Training fold only |
| Output of the `ColumnTransformer` | Everything else | `remainder="drop"` | Not passed to the estimator |

Measured width of that output, as recorded in
`experiments/results/week2_baseline.json`: the approved set gives 4 numeric
columns + 0 missingness indicators + 19 one-hot columns (6 `home_ownership` and
13 `purpose` levels present in the training block) = **23 encoded columns** from
6 inputs. The same builder on the extended sensitivity set gives 45 (18 numeric +
5 indicators, for the five extended columns that do have missing training values,
+ 22 one-hot).

`build_preprocessor` returns the unfitted transformer. The notebook and
`tests/test_preprocessing.py::test_preprocessor_is_returned_unfitted` guard
against accidental pre-fitting.

## 8. What we rejected

- **Global imputation/scaling before the split:** rejected as preprocessing
  leakage.
- **Accuracy-driven resampling or a fixed 0.5 threshold:** rejected as
  unjustified for an imbalanced target with no verified business cost ratio.
- **SMOTE before cross-validation:** rejected because synthetic observations
  could cross fold boundaries; any experiment must be inside the fold.
- **Full-data feature selection or PCA:** rejected because it would inspect
  validation/test information; if evaluated, fit only within training folds. The
  one selection statistic that is not a transformer—the cardinality cut—is
  therefore called on the training block only, as recorded in section 1.
- **One-hot encoding IDs, free text or postal codes:** rejected for
  cardinality, privacy and proxy concerns.
- **Treating missing values as MCAR by default:** rejected because measured
  missingness varies by field, target and issue year.
- **Using grey-zone grade/rate/installment without a sensitivity analysis:**
  rejected as the only reported result; compare with and without these
  lender-policy variables.
