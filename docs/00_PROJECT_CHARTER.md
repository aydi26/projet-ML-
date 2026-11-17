# 00 — Project Charter

> **Milestone 1 · 15 % of the grade · Owner: Module 1**
> Covers *Step 1 — Kick-off* and the report section **Business scope**.
> Assessment criteria: *"Relevance of the topic, clarity of the problem
> statement, quality and suitability of the selected dataset."*

**Write this document FIRST, before any code.** The rest of the project is
judged against the problem statement fixed here.

---

## 1. Identity

| Field | Value |
|---|---|
| Group number | *TODO* |
| Members | O · C · R · A |
| Major | Data & Artificial Intelligence |
| Course | ML-2026, ESILV — N. Mellouli |
| Kick-off date | 2026-11-09 |

---

## 2. Business case

> The guidelines ask you to *"define precisely the problem you want to solve,
> the objective of your project, and how this is directly linked to your field
> of specialization. This will directly influence the type of data you need."*

### 2.1 The decision being automated
*TODO — Name the concrete decision, who makes it today, and on what basis.
Not "predict defaults" but "decide, at origination, whether to fund a
36-month consumer loan, and at what rate".*

### 2.2 Why it matters
*TODO — What does an error cost? Be specific about the asymmetry: a funded
loan that defaults loses principal; a rejected good borrower loses margin.
This asymmetry is what justifies your metric choice later — the grader will
check that the two are consistent.*

### 2.3 Link to the Data & AI major
*TODO — The applied domain is credit risk, but the methodological
contribution is what ties this to the major: a leakage-controlled AutoML
protocol and a controlled comparison between model families. State it
explicitly; "we are in Data & AI so anything goes" is not an argument.*

### 2.4 Success criteria
*TODO — Define what "done" looks like before you start, so you cannot move
the goalposts later. Three axes:*

| Axis | Target | How it will be measured |
|---|---|---|
| Predictive | *TODO* | *TODO* |
| Methodological | *TODO* | *TODO* |
| Reproducibility | *TODO* | *TODO* |

---

## 3. Scope

### In scope
*TODO*

### Out of scope
*TODO — Writing this down protects you. Anything not listed here that appears
in week 4 is scope creep, and scope creep is why projects miss milestone 4.*

### Assumptions
*TODO — e.g. the snapshot is representative; the label definition is stable;
applicants are independent.*

---

## 4. Dataset

| Field | Value |
|---|---|
| Name | *TODO* |
| Source / URL | *TODO* |
| Snapshot / version | *TODO* |
| Licence and terms of use | *TODO* |
| Raw size (rows × columns, bytes) | *TODO* |
| Target variable and its definition | *TODO* |
| Positive class rate | *TODO* |

### 4.1 Why this dataset and not another
*TODO — The grader scores "quality and suitability". Argue on: availability
of a time axis, realistic class imbalance, interpretable features, published
benchmarks, and whether it fits on a laptop. Name at least one dataset you
rejected and why.*

### 4.2 Known quality issues
*TODO — List what you already know is wrong with it before you open it.
Honest anticipation here reads very differently from surprise in week 3.*

### 4.3 Ethical and legal considerations
*TODO — Personal data, protected attributes, selection bias in how the data
was collected. Credit data raises fairness questions even when the protected
attribute is absent, because proxies exist.*

---

## 5. Problem formalisation

*TODO — Translate section 2 into mathematics. Define the input space, the
label, the function being estimated, and the constraint on what information
may enter the features. One paragraph, then one display equation.*

**Task type:** *TODO (binary classification / regression / ranking)*
**Primary metric:** *TODO — and a one-line justification tied to §2.2*
**Secondary metrics:** *TODO*

---

## 6. Team organisation

| Module | Scope | Owner |
|---|---|---|
| 1 | Data engineering & data quality | **O** |
| 2 | Validation protocol & baseline | **C** |
| 3 | AutoML pipeline v0.1 → v0.3 | **R** |
| 4 | Advanced algorithm & evaluation | **A** |

Detailed responsibilities, hand-offs and defense questions:
`ai_governance/CONTRIBUTIONS.md`.

---

## 7. Sign-off

Milestone 1 is complete when every *TODO* above is resolved and all four
members have read and agreed to this document.

| Member | Date | Agreed |
|---|---|---|
| O | | ☐ |
| C | | ☐ |
| R | | ☐ |
| A | | ☐ |
