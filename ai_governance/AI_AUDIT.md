# AI_AUDIT — Catch & Correct Report

**Group 1 · ML-2026, ESILV**
Criterion 2 — **5 points**. Required: **≥ 4 substantive flaws, minimum 1 per student.**

---

## The rule that decides this criterion

> *"Claiming the AI made zero errors scores 0/5."*

Full credit:

> *"Catches ≥ 4 substantive flaws (preprocessing leakage, wrong imbalance
> metric, violated test assumptions) with root-cause analysis and verified fixes."*

Failing:

> *"Claims AI made zero mistakes; catches only typos; final pipeline contains
> undetected leakage or hallucinated APIs."*

**A typo is not a finding.** A finding changes a number, a conclusion, or the
validity of the protocol.

---

## Entry template

```markdown
### A-N — <short title>

- **Author:** <name>  ·  **Date:** YYYY-MM-DD  ·  **Module:** <1-4>
- **Severity:** critical (invalidates results) | major (changes numbers) | minor
- **Location:** `path/to/file.py:LINES` or notebook cell
- **Related prompt:** P-__

**What the AI produced**
```python
# the flawed snippet, verbatim
```

**Why it is wrong — root cause**
> Not "it was wrong" but *why the model produced it*: a pattern that is correct
> for i.i.d. data applied to time-ordered data, a library default that assumes
> balanced classes, an API that does not exist, …

**How we detected it**
> Code review / a failing test / an implausible metric / a manual check.

**Measured impact**
> before → after, with numbers. This is what distinguishes a real finding.

**Fix applied**
```python
# the corrected snippet
```

**Regression guard**
> `tests/test_*.py::<test_name>` — so it cannot come back.
```

---

## Where to look

These are **hypotheses to verify with your own measurements**, not findings to
copy. An entry you did not reproduce is a fabricated result.

| # | Flaw to look for | Typical origin |
|---|---|---|
| 1 | Transformer fitted before the train/test split | "preprocess then split" tutorials |
| 2 | Resampling applied outside the cross-validation fold | every SMOTE example online |
| 3 | Accuracy reported on an imbalanced target | `sklearn`'s default `score()` |
| 4 | Random split applied to time-ordered data | the default suggestion of every LLM |
| 5 | Features recorded after the outcome kept in the matrix | public notebooks on public datasets |
| 6 | Early stopping or threshold tuned on the test set | raises no error, invisible in review |
| 7 | Feature selection performed on the full dataset | "select features, then cross-validate" |
| 8 | Statistical test used without checking its assumptions | normality, equal variance, independence |
| 9 | Unequal hyperparameter budget between compared models | tuned new model vs default baseline |
| 10 | Hallucinated API — a function or argument that does not exist | confident invention |
| 11 | Fabricated reference or benchmark figure | confident invention |
| 12 | Survivorship / censoring bias in cohort construction | filtering on an outcome column |

> **The 10/20 cap.** Red-Flag Modifier 2 caps the technical grade at 10/20 for
> *"fitting scalers, imputers, or SMOTE prior to train/validation split
> **without fixing it in AI_AUDIT.md**"*. Catching and documenting it here is
> what protects the grade — so if it happened, write it up rather than quietly
> correcting it.

---

## Entries

### A-1 — **O** · Mixed ID types break cohort caching

- **Author:** O (drafted with AI assistance; reviewed and accepted by O on 2026-11-21) · **Date documented:** 2026-11-21 · **Module:** 1
- **Severity:** major (cohort construction failed before the cache could be written)
- **Location:** `src/data/cohort.py`, chunked CSV read
- **Related prompt:** P-5

**What the AI produced**
> The earlier cohort reader allowed pandas to infer the `id` dtype while reading chunks. The exact pre-fix source is not retained in Git history, so no verbatim flawed snippet is reproduced.

**Why it is wrong — root cause**
> A CSV chunk with numeric-looking IDs was inferred as integer, while a later chunk contained a string ID. The resulting mixed-type column could not be consistently converted to Parquet's integer type.

**How we detected it**
> O ran the cohort command and reported PyArrow's `ArrowInvalid`: it could not convert `'39310118'` from string to `int64` in column `id`.

**Measured impact**
> Before the fix, cohort construction failed during Parquet caching. After reading `id` as pandas string dtype, the synthetic regression case preserved the late string ID through the Parquet round-trip; the full cohort rebuild succeeded with 1,004,500 rows (the pre-window cohort of 2026-11-21; the same build now yields 589,249 rows after the maturity window added on 2026-11-25).

**Fix applied**
```python
pd.read_csv(
    _raw_path(),
    usecols=usecols,
    dtype={"id": "string"},
    chunksize=200_000,
    low_memory=False,
)
```

**Regression guard**
> `tests/test_cohort.py::test_build_cohort_caches_mixed_id_chunks_as_strings`

**Verification status**
> The test passed in the focused suite. Status: drafted with AI assistance; reviewed and accepted by O on 2026-11-21.

### A-2 — **C** · Splitting, leakage or statistical assumptions
*TODO(C): flaws 4, 7 or 8 — a random split on ordered data, feature selection
on the full dataset, or a test applied without checking its assumptions.*

### A-3 — **R** · Metric choice or comparison fairness
*TODO(R): flaws 3 or 9 — accuracy on an imbalanced target, or a tuned new model
compared against a default-parameter baseline.*

### A-4 — **A** · Early-stopping leakage or a hallucinated API
*TODO(A): flaws 6, 10 or 11 — the stopping epoch chosen on test, a function or
argument that does not exist, or a fabricated reference.*

### A-5 — **O** · Unverified Lending Club fields passed feature selection

- **Author:** O (drafted with AI assistance; reviewed and accepted by O on 2026-11-21) · **Date:** 2026-11-21 · **Module:** 1
- **Severity:** major (the selector contradicted the documented point-in-time rule)
- **Location:** `src/features/engineering.py`, `select_feature_columns`
- **Related prompt:** P-1

**What the AI produced**
```python
excluded = set(META_COLUMNS) | {"earliest_cr_line", "emp_length", "title", "desc", "zip_code"}
if not include_grey_zone:
    excluded |= set(GREY_ZONE_COLUMNS)

for col in df.columns:
    if col in excluded:
        continue
    if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
        numeric_cols.append(col)
```

**Why it is wrong — root cause**
> A denylist silently treated every numeric or low-cardinality field not explicitly excluded as safe. That contradicted the data dictionary's rule that timing-unverified candidates must be held out.

**How we detected it**
> A 1,000-row sample from the local raw CSV was read, the configured leakage columns were removed as in cohort construction, and the previous selector was run after row-wise engineering. The selected names were compared with the `Unverified` rows in the data dictionary.

**Measured impact**
> Before the fix, the selector returned 105 features, including 77 raw fields marked Unverified. After the fix, the default set contained 6 features (5 source fields plus `fico_mean`) and none of the unverified fields; an explicit grey-zone sensitivity option returned 11.

**Fix applied**
```python
allowed_lending_club = set(ORIGINATION_COLUMNS)
allowed_derived = {"fico_mean"}
if include_grey_zone:
    allowed_lending_club |= set(GREY_ZONE_COLUMNS)
    allowed_derived.add("installment_to_monthly_inc")
```
The selector now applies this allowlist only to the Lending Club schema; generic fixture frames retain their existing selection behavior.

**Regression guard**
> `tests/test_preprocessing.py::test_lending_club_features_require_timing_review`

**Verification status**
> The focused preprocessing tests pass. The timing allowlist is evidence-based. Status: drafted with AI assistance; reviewed and accepted by O on 2026-11-21.

---

## Summary table

Fill this in as entries are added; it is what a grader reads first.

| ID | Title | Author | Severity | Impact (before → after) | Guard |
|---|---|---|---|---|---|
| A-1 | Mixed ID types break Parquet cohort caching | O | major | cohort build fails -> mixed ID string round-trips; full cohort rebuild succeeds | `test_build_cohort_caches_mixed_id_chunks_as_strings` |
| A-5 | Unverified features passed the Lending Club selector | O | major | 105 selected, 77 unverified -> 6 default, 0 unverified | `test_lending_club_features_require_timing_review` |
| A-2 | | C | | | |
| A-3 | | R | | | |
| A-4 | | A | | | |

---

## Honesty note

If one of the hypotheses above does **not** reproduce in your runs, document
what you observed instead. A documented non-reproduction is a genuine audit
finding. A copied finding you never measured is a fabricated result, which the
brief grades as a major methodological failure — the same category as the flaw
you were pretending to catch.
