# AI_AUDIT — Catch & Correct Report

**Group XX · ML-2026, ESILV**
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

### A-1 — *TODO: Module 1 owner*
Suggested area: preprocessing or cohort construction (flaws 1, 2, 12).

### A-2 — *TODO: Module 2 owner*
Suggested area: splitting, leakage, or statistical assumptions (flaws 4, 7, 8).

### A-3 — *TODO: Module 3 owner*
Suggested area: metric choice or comparison fairness (flaws 3, 9).

### A-4 — *TODO: Module 4 owner*
Suggested area: early-stopping leakage or a hallucinated API (flaws 6, 10, 11).

---

## Summary table

Fill this in as entries are added; it is what a grader reads first.

| ID | Title | Author | Severity | Impact (before → after) | Guard |
|---|---|---|---|---|---|
| A-1 | | | | | |
| A-2 | | | | | |
| A-3 | | | | | |
| A-4 | | | | | |

---

## Honesty note

If one of the hypotheses above does **not** reproduce in your runs, document
what you observed instead. A documented non-reproduction is a genuine audit
finding. A copied finding you never measured is a fabricated result, which the
brief grades as a major methodological failure — the same category as the flaw
you were pretending to catch.
