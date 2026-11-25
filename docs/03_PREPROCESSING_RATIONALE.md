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

## 2. Row-wise vs. fitted transformations

| Transformation | Kind | Why / where |
|---|---|---|
| Parse `int_rate`, `revol_util` and compatible percentage strings | Row-wise | Strip a percent sign if present, convert to numeric and divide by 100. No other rows are consulted. |
| Parse `emp_length` to numeric years | Row-wise | Map `< 1 year` to 0.5 and `10+ years` to 10, then parse the number. The field is currently unverified and held out. |
| Credit-history length in months | Row-wise | Difference between the issue month and earliest credit-line month; issue date remains split metadata, not a model feature. `earliest_cr_line` timing is unverified, so the derived feature is held out. |
| Loan-to-income ratio | Row-wise | `loan_amnt / (max(annual_inc, 0) + 1)`. `loan_amnt` timing is unverified, so the derived feature is held out. |
| Installment-to-monthly-income ratio | Row-wise | `installment / (max(annual_inc, 0) / 12 + 1)`. Available only in the opt-in grey-zone sensitivity set. |
| FICO midpoint | Row-wise | Mean of `fico_range_low` and `fico_range_high`; both source definitions refer to the range at loan origination. Included in the allowlist. |
| Open-to-total-account ratio | Row-wise | `open_acc / total_acc`; zero denominator becomes missing. Both inputs are currently unverified, so the derived feature is held out. |
| Missingness indicators | Row-wise | Boolean missingness for selected sparse fields; the current Lending Club sparse-history indicators are held out with their unverified inputs. |
| Numeric median imputation | Fitted | Median is estimated on training data by `SimpleImputer(strategy="median", add_indicator=True)`. |
| Categorical imputation | Fitted | Constant `"MISSING"` is applied by a fitted `SimpleImputer`. |
| One-hot vocabulary | Fitted | `OneHotEncoder(handle_unknown="ignore")` learns categories from training rows only. |
| Numeric standardization | Fitted | `StandardScaler` learns training-fold means and scales; disable for scale-insensitive tree models. |
| Feature selection or resampling, if evaluated | Fitted | Must be inside each training fold; not performed on the full cohort. |

`engineer_features` is intended to be a pure row-wise transformation. Notebook
2.2 compares processing the demonstration rows together versus in batches; the
equivalence check must pass before changing that implementation.

## 3. Missing-value handling

| Field group | Observed pattern | Strategy | Justification | Indicator |
|---|---|---|---|---|
| Numeric candidate fields | Several fields are skewed; many have meaningful tails. | Median imputation, fitted in the training fold. | Less sensitive to skew and extreme values than the mean. | `SimpleImputer(add_indicator=True)` adds indicators for columns that are missing during fit. |
| Categorical candidate fields | Missingness may be structural or informative. | Impute a literal `"MISSING"` category, then one-hot encode. | Preserves a distinct missing category without estimating a statistic. | The missing category is represented by its encoded column. |
| Joint/second-applicant fields | All missing in the individual-loan cohort. | Exclude. | No information is available in this population. | Not applicable. |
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
| High-cardinality categorical fields | `select_feature_columns` excludes categoricals with more than 60 observed levels. `title`, `desc` and `zip_code` are explicitly excluded. | Avoids unbounded one-hot expansion and limits free-text/geographic proxy risks. The 60-level cutoff is a project rule, not a statistically optimized threshold. |
| Target/mean encoding | Not used. | It uses labels and would require inner cross-fitting inside each training fold. |

## 5. Scaling

| Model family | Scaling choice | Why |
|---|---|---|
| Linear / regularized models | `StandardScaler` after numeric imputation. | Puts features on comparable scales for regularization and optimization. |
| Tree ensembles | Use `build_preprocessor(..., scale=False)` where supported by the model pipeline. | Axis-aligned tree splits are generally insensitive to monotone rescaling. |
| Neural network | Standardize numeric inputs. | Improves gradient conditioning; exact implementation belongs to Module 4. |

Scaling is per model family, not a global preprocessing rule.

## 6. Imbalance handling

The filtered cohort has a 15.915% positive rate. This module does not resample or
change the class distribution during preprocessing. Keep the validation/test
distribution unchanged. Module 2 owns the model comparison and should evaluate
class weighting and a decision threshold selected on validation data. If
over/undersampling or SMOTE is tested, place the sampler inside the
cross-validation training pipeline; never resample before splitting.

## 7. Final preprocessing specification

The table describes the current implementation in
`src/features/preprocessing.py`. The feature list must first pass the
point-in-time review and leakage guard.

| Order | Applies to | Transformer / operation | Fitted on |
|---:|---|---|---|
| 1 | Candidate input frame | `engineer_features` row-wise parsing, ratios, duration and missingness indicators | No fit; each row independently |
| 2 | Numeric selected columns | Median `SimpleImputer(add_indicator=True)` | Training fold only |
| 3 | Numeric selected columns, for models needing scale | `StandardScaler` | Training fold only |
| 4 | Categorical selected columns | `SimpleImputer(strategy="constant", fill_value="MISSING")` | Training fold only |
| 5 | Imputed categorical columns | `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` | Training fold only |
| 6 | All other columns | `ColumnTransformer(remainder="drop")` | Not passed to estimator |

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
  validation/test information; if evaluated, fit only within training folds.
- **One-hot encoding IDs, free text or postal codes:** rejected for
  cardinality, privacy and proxy concerns.
- **Treating missing values as MCAR by default:** rejected because measured
  missingness varies by field, target and issue year.
- **Using grey-zone grade/rate/installment without a sensitivity analysis:**
  rejected as the only reported result; compare with and without these
  lender-policy variables.
