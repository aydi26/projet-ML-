# PROMPT_LOG — Constrained AI Interactions

**Group 1 · ML-2026, ESILV**
Criterion 1 — **4 points**. Required: **4–6 entries, minimum 1 per student.**

---

## What full credit looks like

> *"Prompts specify data schema, leakage boundaries, statistical assumptions,
> and fallback tests; clear iteration from bare to constrained prompts."*

What scores zero:

> *"Relies on vague one-shot prompts ('Build a model for this CSV'); missing log
> or fewer than 4 entries."*

**Why constraint is the graded skill.** Ruta et al. (2025) measured the same
model going from **32.5 % to 92.5 %** accuracy once the analyst named the target
statistical test, listed the assumptions to verify, and specified a fallback.
Unconstrained models skip foundational checks and introduce silent leakage. So
each entry below must show the **iteration**: the bare prompt you started from,
what was wrong with the output, and the constrained prompt that replaced it.

The four slide-21 moves to apply in every prompt:
1. **load + inspect** — show first rows, dtypes, missingness
2. **check missingness** — which columns? related to other variables?
3. **fit a model** — name the model, name the features
4. **check your work** — what assumptions? what could go wrong?

---

## Required topic coverage

The brief names the high-stakes decisions to document. Cover all three:

| Topic | Entry | Author |
|---|---|---|
| Feature engineering & data leakage prevention | ☐ P-1 | **O** (module 1) |
| Statistical test selection and assumption checking (normality, collinearity, class imbalance) | ☐ P-2 | **C** (module 2) |
| Model selection, hyperparameter tuning, and metric choice | ☐ P-3 | **R** (module 3) |
| Out-of-course algorithm & comparison protocol | ☐ P-4 | **A** (module 4) |

---

## Entry template

Copy this block for each entry. Store the raw transcript in
`ai_governance/prompts/P-N_<slug>.md` and link it.

```markdown
### P-N — <short title>

- **Author:** <name>  ·  **Date:** YYYY-MM-DD  ·  **Tool:** <name + version>
- **Module:** <1-4>
- **Decision at stake:** <feature engineering | leakage | test selection | model/metric choice>
- **Raw transcript:** `prompts/P-N_<slug>.md`

**Bare prompt (first attempt)**
> ...

**What was wrong with the output**
> ...

**Constrained prompt (what we actually used)**
> ...
> - Schema: <columns, dtypes, row count>
> - Leakage boundary: <what the model may NOT see, and why>
> - Assumptions to verify: <normality / homoscedasticity / collinearity / independence / class balance>
> - Fallback: <what to do if an assumption fails>
> - Output contract: <format expected, so the answer is checkable>

**Output: kept / rejected**
> ...

**Human verification performed**
> ...  ← this is the part that earns the marks

**Landed in the repo at**
> `path/to/file.py:LINES` or `notebooks/...`
```

---

## Entries

### P-1 — **O** · Feature engineering & leakage prevention

**P-1 draft record (prepared from available history; O must review and sign).**
The available chat history is
summarized; the full raw exchange was not retained. See
`prompts/P-1_feature-engineering-leakage.md` for the surviving excerpt and
verification notes.

Constrain the prompt with the full column schema, state explicitly which columns
are recorded **after** the outcome is known, and require the assistant to
classify every proposed feature as row-wise or fitted. Then verify the
classification yourself — that judgement is what the grader is testing, and it
is the one an assistant gets wrong.

---

**P-1 — recorded implementation and verification**

- **Author:** O (draft; confirmation pending) · **Date documented:** 2026-11-21 · **Tool:** AI assistant; exact model/version not retained
- **Module:** 1
- **Decision at stake:** distinguish row-wise feature engineering from transformations that must be fitted on training folds, and avoid timing-unverified model features.
- **Raw transcript:** `prompts/P-1_feature-engineering-leakage.md` (excerpts only; the full earlier exchange was not retained).
- **Bare prompt:** "fix the notebook you know already my tasks"
- **What was missing:** the initial request did not specify the schema, decision-time boundary, or leakage tests. The resulting data inventory therefore does not certify candidate-field timing; those fields remain Unverified.
- **Constrained request applied:** classify transformations as row-wise or fitted; fit imputation, scaling, encoder vocabulary, selection, and resampling inside training folds; do not infer decision-time availability from names or correlations; test batch invariance, unfitted state, and unseen categories.
- **Schema:** Lending Club raw CSV, 2,260,701 rows × 151 columns; filtered cohort 1,004,500 rows.
- **Leakage boundary:** exclude identifiers, target/split fields, post-outcome fields, and features without verified decision-time availability.
- **Assumptions and fallback:** row-wise transforms must not depend on other observations; fit learned steps on training data only; hold timing-unverified features out and tolerate unseen categories at transform time.
- **Output contract:** provide a row-wise/fitted decision table and executable checks.
- **Output kept:** the preprocessing decision table and executable checks in notebook 2.2. Timing-unverified fields remain held out, not approved by the AI output.
- **Verification recorded:** notebook execution showed whole-frame engineering equals batched engineering, the preprocessor is unfitted before training, and a later-only category transforms successfully. The focused project test run passed 35 tests. O still needs to inspect and sign off on the field-by-field timing decisions.
- **Landed in:** `notebooks/step2_standard_solutions/2.2_preprocessing.ipynb`, `docs/03_PREPROCESSING_RATIONALE.md`, `src/features/engineering.py`, `src/features/preprocessing.py`, and `tests/test_preprocessing.py`.

### P-2 — **C** · Statistical test selection & assumption checking

*TODO(C): write this entry using the template above.*

Name the test you intend to use, list its assumptions (normality, equal
variance, independence, collinearity), and demand a fallback for each one that
might fail. This is the exact pattern Ruta et al. measured going from 32.5 % to
92.5 %, so an entry here that shows the bare → constrained iteration is the
strongest evidence available for this criterion.

---

### P-3 — **R** · Model selection, tuning & metric choice

*TODO(R): write this entry using the template above.*

Constrain with the class balance, the cost asymmetry from
`docs/00_PROJECT_CHARTER.md` §2.2, and the requirement that the search budget be
identical across model families. Ask explicitly what metric is appropriate given
the imbalance, and reject the answer if it proposes accuracy.

---

### P-4 — **A** · Out-of-course algorithm & comparison protocol

*TODO(A): write this entry using the template above.*

Constrain with the architecture, the reference paper, the equal-budget
comparison protocol, and an explicit instruction on which split early stopping
may read from. Assistants default to passing the test set as the evaluation set
— if yours does, that is your `AI_AUDIT.md` entry A-4 written for you.

---

### P-5 — *optional, any member* · Reference verification

If an assistant suggested a paper or a benchmark figure, the prompt you used to
verify it against the source is a legitimate entry — and the outcome of that
verification belongs in `AI_AUDIT.md`.

---

## Disclosure

> **Brief, Red-Flag Modifier 1 — Undisclosed AI Use: −4 points.**
> *"Substantial LLM-generated code/prose omitted from PROMPT_LOG.md."*

Anything substantial that an AI produced — code, prose, repository structure,
analysis — must appear here. Disclosure costs nothing: generative tools are
*"permitted as engineering accelerators"*. Omission costs 4 points.

If any part of this repository's structure or tooling was AI-assisted, add an
entry for it now, before you forget which parts.
