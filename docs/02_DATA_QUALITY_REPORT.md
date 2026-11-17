# 02 — Data Quality Report

> **Milestone 2 · Owner: Module 1**
> Covers *Step 2.1 — "check quality, statistical information, define variables,
> imbalancing data, correlation analysis, reduction"*.
> Feeds the report sections **Missing values**, **Imbalanced data**, **Outliers**.
> Notebook: `notebooks/step2_standard_solutions/2.1_raw_data_analysis.ipynb`.

Findings go here as prose and tables; the notebook holds the code that produced
them. Every figure referenced below must exist in `report/figures/`.

---

## 1. Dataset overview

| Metric | Value |
|---|---|
| Rows (raw / after filtering) | *TODO* |
| Columns (raw / modelled) | *TODO* |
| Memory footprint | *TODO* |
| Time span covered | *TODO* |
| Duplicated rows | *TODO* |
| Constant columns | *TODO* |

---

## 2. Missing values

### 2.1 Extent
*TODO — Table of columns above 0 % missing, sorted. Figure: `missingness.png`.*

### 2.2 Mechanism
The rubric expects you to distinguish, not just measure:

| Mechanism | Meaning | How to argue for it |
|---|---|---|
| MCAR | missing independently of everything | missingness uncorrelated with other columns or the target |
| MAR | missingness explained by *observed* variables | missingness predictable from other columns |
| MNAR | missingness depends on the unobserved value itself | domain reasoning; cannot be proven from the data alone |

*TODO — For each major column, state which mechanism you believe applies and
what evidence supports it.*

### 2.3 Is missingness informative about the target?
*TODO — Compare the target rate between missing and non-missing rows. Where the
gap is large, missingness is signal: add an explicit indicator rather than
imputing it away.*

| Column | % missing | Target rate if missing | Target rate if present | Gap | Action |
|---|---|---|---|---|---|
| *TODO* | | | | | |

### 2.4 Structured missingness over time
*TODO — Columns whose availability changes across the time axis are a trap: a
feature present in the training period but absent later will silently degrade.
Plot missingness per period.*

---

## 3. Class imbalance

| Metric | Value |
|---|---|
| Positive rate | *TODO* |
| Imbalance ratio | *TODO* |
| Accuracy of a constant "always negative" model | *TODO* |
| PR-AUC floor (= positive rate) | *TODO* |

*TODO — State plainly why accuracy is inadmissible here. The brief names
"using accuracy on a 99:1 imbalanced dataset" as an example of flawed AI logic
you are expected to catch.*

**Chosen handling strategy:** *TODO — cost-sensitive weighting / resampling /
threshold tuning. Justify, and note that any resampling must happen inside the
cross-validation pipeline, never before the split.*

---

## 4. Outliers

### 4.1 Detection
*TODO — Method and threshold, with a reason for the threshold. Figure:
`outliers.png`.*

| Column | Method | Count flagged | % of rows | Plausible or erroneous? |
|---|---|---|---|---|
| *TODO* | | | | |

### 4.2 Treatment
*TODO — Keep, clip, or drop. Each choice needs a justification.*

> ⚠️ Winsorisation bounds are **statistics estimated from data**. Computing them
> on the full frame before splitting leaks test information. If you clip, the
> quantile estimation belongs inside the pipeline.

---

## 5. Correlation analysis

### 5.1 Pairwise correlation
*TODO — Heatmap (`correlation.png`) and the most collinear pairs.*

### 5.2 Multicollinearity
*TODO — VIF table. VIF > 10 is the usual red flag.*

> Collinearity does not hurt a tree ensemble's predictions, but it makes linear
> coefficients unstable and uninterpretable. Say which of the two claims you are
> making — this is a likely oral question.

### 5.3 Association with the target
*TODO — Use the right test per variable type: point-biserial or Mann-Whitney
for numeric vs binary target, chi-square or Cramér's V for categorical.
Name the test and check its assumptions; do not report a Pearson correlation
between a binary target and a skewed count.*

---

## 6. Dimensionality reduction

*Step 2.1 mentions "reduction" explicitly.*

*TODO — Did you reduce? If yes, by what (variance threshold, correlation
pruning, PCA, model-based selection) and what did it cost in performance? If
no, say so and justify. "We did not need it" is an acceptable answer when
argued; silence is not.*

> ⚠️ Any supervised selection (choosing features by their relationship with the
> target) must happen **inside** the cross-validation fold. Selecting features on
> the full dataset and then cross-validating is leakage, and it is one of the
> easiest ways to lose the 10/20 cap without noticing.

---

## 7. Summary of findings

*TODO — Five bullet points a reader could take away without reading the rest.
This is what goes into the report; the detail above is the supporting evidence.*
