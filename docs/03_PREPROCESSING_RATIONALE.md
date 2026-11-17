# 03 — Preprocessing Rationale

> **Milestone 2 · Owner: Module 1**
> Covers *Step 2.1 — "propose pre-processing with justifications"*.
> Covers the AutoML v0.1 stage *"Data preparation: cleaning missing values,
> encoding variables, and scaling"*.
> Notebook: `notebooks/step2_standard_solutions/2.2_preprocessing.ipynb`.

The word that earns the marks in the guidelines is **justifications**. A table
of transformations is worth little; a table of transformations with a reason per
row is the deliverable.

---

## 1. The non-negotiable rule

Every transformation that **estimates a statistic from the data** — an
imputation value, a scaling mean, an encoder vocabulary, a selection threshold,
a resampling neighbourhood — must be fitted **inside** the cross-validation
pipeline, on the training fold only.

Fitting any of them before the split is the failure the brief names explicitly:

> *"Uncaught Data Leakage (Technical Grade Capped at 10/20): Fitting scalers,
> imputers, or SMOTE prior to train/validation split without fixing it in
> AI_AUDIT.md."*

**Consequence for the code:** preprocessing builders return an **unfitted**
transformer. There is no `fit_transform` on the full frame anywhere in the
repository, and `tests/test_preprocessing.py` enforces it.

---

## 2. Row-wise vs. fitted transformations

| | Row-wise | Fitted |
|---|---|---|
| Depends on other rows? | no | yes |
| Examples | parsing `"13.5%"` → `0.135`, ratio of two columns, date difference | median imputation, standardisation, one-hot vocabulary, target encoding, PCA |
| Safe before the split? | ✅ yes | ❌ **never** |
| Where it lives | `src/features/engineering.py` | `src/features/preprocessing.py` (inside the Pipeline) |

*TODO — classify every one of your transformations into this table before
writing any code. Getting a transformation into the wrong column is the single
most expensive mistake available in this project.*

---

## 3. Missing-value handling

| Column(s) | Mechanism (from doc 02) | Strategy | Justification | Indicator added? |
|---|---|---|---|---|
| *TODO* | MCAR / MAR / MNAR | | | ☐ |

*TODO — Why median and not mean? (Skewed distributions; the mean is dragged by
outliers.) Why a constant for categoricals? Why an explicit indicator where
missingness is informative?*

---

## 4. Encoding of categorical variables

| Column | Cardinality | Encoding | Justification |
|---|---|---|---|
| *TODO* | | | |

Points the grader will probe:

- **Ordinal vs nominal.** A variable with a natural order loses information when
  one-hot encoded. *TODO — which of yours are ordinal?*
- **Unseen categories.** Categories that appear only in the later period must not
  crash the evaluation, and must not be learned from it. *TODO — your policy.*
- **High cardinality.** One-hot on a 500 k-level column is not viable. *TODO —
  what you did instead, and why it is not leaky.*

> ⚠️ Target/mean encoding uses the label. Computed outside the fold it is direct
> leakage. If you use it, it goes inside the pipeline with inner cross-fitting,
> and you say so here.

---

## 5. Scaling

| Model family | Scaling | Why |
|---|---|---|
| Linear / regularised | *TODO* | regularisation penalises coefficients on a common scale |
| Tree ensembles | *TODO* | axis-aligned splits are scale-invariant |
| Neural network | *TODO* | gradient conditioning |

*TODO — Note that scaling is not a global project setting: it is per model
family. Applying one scaler to everything is a sign of a copy-pasted pipeline.*

---

## 6. Imbalance handling

| Option | Mechanism | Risk | Chosen? |
|---|---|---|---|
| Class weighting | reweights the loss | none structural | ☐ |
| Random undersampling | drops majority rows | information loss | ☐ |
| SMOTE | synthesises minority rows | **synthetic rows can cross a fold boundary** | ☐ |
| Threshold tuning | post-hoc on probabilities | threshold must be chosen on validation | ☐ |

*TODO — Justify your choice. Class weighting changes no row, so nothing can
leak across folds; SMOTE is more invasive and must sit inside the pipeline.
Whatever you pick, explain why, and say what you tried and rejected.*

---

## 7. Final preprocessing specification

*TODO — The exact, ordered specification implemented in
`src/features/preprocessing.py`. This table and the code must agree; a reviewer
will check.*

| Step | Applies to | Transformer | Fitted on |
|---|---|---|---|
| 1 | | | training fold only |
| 2 | | | training fold only |

---

## 8. What we rejected

*TODO — Transformations you considered and did not use, with the reason.
Showing the discarded branch is evidence of judgement; the grader cannot
distinguish "chose well" from "only knew one option" unless you tell them.*
