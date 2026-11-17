# 01 — Data Dictionary

> **Milestone 2 · Owner: Module 1**
> Covers *Step 2.1 — "define variables"*.
> Feeds the report section **Data description and exploration**.

A variable you cannot describe is a variable you cannot defend at the oral.
This file is also where the **availability-at-decision-time** audit lives — the
single most important column in the table below is not `dtype`, it is
**`available_at_decision`**.

---

## 1. How to fill this in

For every column in the raw file, answer:

1. **What is it?** One sentence in plain English.
2. **When is it recorded?** Before the decision, at the decision, or after the
   outcome is known?
3. **Can the model use it?** If it is recorded after the outcome, **no** — using
   it is target leakage, which caps the technical grade at 10/20.

Generate the skeleton from the raw header, then fill the last three columns by
hand. Do not let an LLM fill `available_at_decision` for you: that judgement is
exactly what you are being graded on, and it is the one an LLM gets wrong.

---

## 2. Variable inventory

| # | Column | dtype | Description | Unit / range | % missing | Recorded when | Available at decision? | Decision |
|---|--------|-------|-------------|--------------|-----------|---------------|------------------------|----------|
| 1 | *TODO* | | | | | before / at / after | ✅ / ❌ | keep / drop / engineer |
| 2 | | | | | | | | |
| 3 | | | | | | | | |

> Keep **every** raw column in this table, including the ones you drop. A
> reviewer must be able to see that you considered a column and rejected it,
> not that you never noticed it.

---

## 3. Target variable

| Field | Value |
|---|---|
| Name | *TODO* |
| Definition | *TODO — the exact rule that maps raw status to 0/1* |
| Positive class | *TODO* |
| Positive rate | *TODO* |
| Censoring / incomplete outcomes | *TODO — which rows have no final outcome yet, and what you did with them* |

### 3.1 Label construction rule
*TODO — Write the rule as code-like pseudocode. Ambiguity here propagates
into every number you report.*

### 3.2 Why rows were excluded
*TODO — Excluding rows changes the population your model is valid for. State
how many rows each filter removed and what bias it introduces.*

| Filter | Rows before | Rows after | Bias introduced |
|---|---|---|---|
| *TODO* | | | |

---

## 4. Columns excluded for leakage

Columns recorded **after** the outcome is known. Each needs a one-line reason.

| Column | Why it leaks |
|---|---|
| *TODO* | *TODO* |

> This table is the evidence for `AI_AUDIT.md`. Public baselines and
> LLM-generated pipelines routinely keep these columns and report inflated
> scores; your job is to notice and to quantify the inflation.

---

## 5. Grey-zone columns

Columns that are technically available at decision time but whose use is a
modelling choice rather than an obvious yes.

| Column | Argument for including | Argument against | Decision |
|---|---|---|---|
| *TODO* | | | |

*Example of the reasoning expected: a lender-assigned risk grade is available
at origination, but using it means partly predicting the lender's own
scorecard rather than the borrower's behaviour. Run both variants and report
both — this is a strong answer to a live "what-if" question at the defense.*

---

## 6. Derived features

Features you create. Each must state what it is a function of, and be checked
for leakage: a feature computed from a statistic of the whole dataset (a mean,
a quantile, a target encoding) is **not** row-wise and must be fitted inside the
pipeline, not here.

| Feature | Formula / rule | Inputs | Row-wise? | Rationale |
|---|---|---|---|---|
| *TODO* | | | ✅ / ❌ | |
