# PROMPT_LOG — Constrained AI Interactions

**Group XX · ML-2026, ESILV**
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
| Feature engineering & data leakage prevention | ☐ P-__ | |
| Statistical test selection and assumption checking (normality, collinearity, class imbalance) | ☐ P-__ | |
| Model selection, hyperparameter tuning, and metric choice | ☐ P-__ | |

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

### P-1 — *TODO: Module 1 owner*

Suggested topic: **feature engineering & leakage prevention.** Constrain with
the full column schema, state which columns are recorded after the outcome, and
require the model to classify each proposed feature as row-wise or fitted.

---

### P-2 — *TODO: Module 2 owner*

Suggested topic: **statistical test selection and assumption checking.** Name
the test you intend to use, list its assumptions, and demand a fallback for each
one that might fail. This is the exact pattern Ruta et al. measured.

---

### P-3 — *TODO: Module 3 owner*

Suggested topic: **model selection, hyperparameter tuning and metric choice.**
Constrain with the class balance, the business cost asymmetry, and the
requirement that the search budget be identical across model families.

---

### P-4 — *TODO: Module 4 owner*

Suggested topic: **the out-of-course algorithm.** Constrain with the
architecture, the reference paper, the equal-budget comparison protocol, and an
explicit instruction on where early stopping may read from.

---

### P-5 — *optional*

Suggested topic: **reference verification.** If any assistant suggested a paper
or a benchmark figure, the prompt you used to verify it against the source is a
legitimate entry — and the verification outcome belongs in `AI_AUDIT.md`.

---

## Disclosure

> **Brief, Red-Flag Modifier 1 — Undisclosed AI Use: −4 points.**
> *"Substantial LLM-generated code/prose omitted from PROMPT_LOG.md."*

Anything substantial that an AI produced — code, prose, repository structure,
analysis — must appear here. Disclosure costs nothing: generative tools are
*"permitted as engineering accelerators"*. Omission costs 4 points.

If any part of this repository's structure or tooling was AI-assisted, add an
entry for it now, before you forget which parts.
