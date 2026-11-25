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
| Group number | 1 |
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
We study how a lender could use information available when a 36-month
individual consumer loan is originated to estimate its risk of charge-off or
default. The model is a **risk-ranking aid for a human underwriter**, not an
automatic approval, rejection, or interest-rate-setting system. The available
dataset contains accepted loans only, so it cannot establish what would have
happened to rejected applicants or support claims about all applicants.

### 2.2 Why it matters
The errors have asymmetric consequences. A loan that defaults can cause losses
to the lender and financial harm to the borrower; a false alarm can deny or
delay credit to someone who would have repaid. The dataset does not provide
loan-level loss given default, funding costs, or a defensible cost ratio, so we
will not claim to optimize financial profit or choose a deployment threshold
from these data alone. We will prioritize **average precision (area under the
precision-recall curve)** for ranking under class imbalance, report operating
metrics at a threshold selected on validation data, and discuss the limits of
that threshold.

### 2.3 Link to the Data & AI major
This project applies supervised learning to credit-risk assessment and
demonstrates a reproducible Data & AI workflow: data profiling, point-in-time
feature review, leakage controls, temporally appropriate validation, and a
controlled comparison of model families. The goal is to assess whether the
models rank risk consistently on later loan vintages, not to infer causation or
replace a lender's underwriting policy.

### 2.4 Success criteria

| Axis | Target | How it will be measured |
|---|---|---|
| Predictive | On the frozen test set, report average precision and uncertainty, and compare it with the positive-rate reference of the block being scored (average precision's chance level is that block's own prevalence: train 13.25%, validation 15.12%, test 14.70%) and the agreed baseline. Claim a model improvement only under the decision rule frozen by Module 2 before final test scoring. | One shared metric implementation and the frozen split; report secondary discrimination, threshold and calibration metrics without selecting a model on test results. |
| Methodological | Define the eligible population and label; use only defensible origination-time features; fit learned preprocessing on training folds; freeze train/validation/test boundaries before model selection; score the test set once. | Data dictionary, leakage tests, split tests, preprocessing tests and the written evaluation protocol. |
| Reproducibility | A teammate can recreate the cohort and reported results from the documented dataset snapshot, environment, code and seeds without committing the raw data. | Documented commands, pinned dependencies, saved experiment configurations and a passing compliance check. |

The exact split, comparison budget, uncertainty procedure and model-selection
rule are owned by Module 2 and must be frozen in `docs/04_LEARNING_TESTING_PLAN.md`
before model fitting.

---

## 3. Scope

### In scope
- Profile the accepted-loan snapshot and document data quality and provenance.
- Study 36-month individual loans with resolved terminal outcomes:
  `Charged Off` or `Default` is positive; `Fully Paid` is negative.
- Construct origination-time features, document exclusions, and prevent
  post-origination or post-outcome information from entering the model.
- Compare the agreed baseline, AutoML versions and the separate advanced
  algorithm under one frozen validation protocol.
- Report discrimination, threshold-dependent errors, calibration where
  relevant, uncertainty, limitations and ethical risks.

### Out of scope
- Automated approval, rejection, pricing or credit-limit decisions.
- Estimating outcomes for rejected applications or claiming performance on the
  full applicant population; rejected applications are not in the selected
  accepted-loan file.
- Causal claims about the effect of loan terms or borrower attributes.
- Production deployment, live lender integration, legal compliance
  certification, and a financial-profit estimate without verified cost data.
- Treating a public dataset as representative of current lending markets or
  using sensitive/proxy attributes without an explicit fairness review.

### Assumptions
- The local CSV corresponds to the Kaggle dataset's version 3 snapshot named
  `accepted_2007_to_2018Q4.csv`; its filename, 151-column schema, row count and
  observed issue-date range are consistent with that source record. These
  checks do not prove provenance on their own, so the SHA-256 of the local
  uncompressed CSV is recorded in `src/config.py` (`RAW_SHA256_CSV`) and can be
  re-verified with `src.data.loading.verify_raw_checksum()`:
  `3eae03c28fd9d2e8a076ebeb73507e8d4d0f44d90500decdb0936e0933d1f36a`.
- The selected terminal statuses are usable historical labels for the
  population of accepted, 36-month individual loans. Filtering to resolved
  outcomes can over-represent loans that resolved sooner, especially in recent
  vintages; this limitation must be examined and reported.
- Applicant observations are treated as independent only if the validation
  audit finds no material repeated-entity leakage. The available data may not
  provide a reliable person identifier for that audit.
- Historical patterns may not persist under changes in underwriting policy,
  macroeconomic conditions, or lending operations.
- Variables considered for modelling are available at or before origination;
  this timing must be checked field by field rather than inferred from
  correlation with the target.

---

## 4. Dataset

| Field | Value |
|---|---|
| Name | Lending Club accepted loan data, `accepted_2007_to_2018Q4.csv` |
| Source / URL | [Kaggle: All Lending Club loan data](https://www.kaggle.com/datasets/wordsforthewise/lending-club), uploaded by `wordsforthewise` |
| Snapshot / version | Kaggle dataset version 3 (page metadata dated 2019-04-10); filename covers accepted loans through 2018 Q4 |
| Licence and terms of use | Kaggle listing metadata identifies CC0 1.0. Review the listing and any applicable original-source terms before reuse or redistribution; this project does not redistribute the raw CSV. |
| Raw size (rows × columns, bytes) | 2,260,701 data lines × 151 columns, of which 2,260,668 are loans (33 are per-quarter funding totals); 1,675,133,810 bytes in the local CSV |
| Target variable and its definition | `target = 1` for `Charged Off` or `Default`; `target = 0` for `Fully Paid`, after filtering to 36-month individual loans |
| Positive class rate | 14.03% in the modelling cohort (589,249 loans: 36-month, individual, resolved, issued 2012-01…2015-12). Before the maturity window it reads 15.92% on 1,004,500 loans, but that figure is inflated by right-censored 2016-2017 vintages — see `docs/04` section 1. |

### 4.1 Why this dataset and not another
The snapshot provides 2.26 million accepted-loan records, loan-level
origination attributes, a monthly issue date from June 2007 through December
2018, and a naturally imbalanced terminal-outcome target. Those properties
support data-quality analysis and a chronological evaluation. Many fields have
domain-readable meanings (for example loan amount, term and income), although
availability and leakage still require field-level review. The raw CSV is
1.68 GB; a 200,000-row, 151-column sample used about 574 MB in this environment
(7.8 GiB RAM), so chunked reads and a restricted modelling cohort are necessary
for comfortable analysis.

The **Default of Credit Card Clients** dataset (UCI; 30,000 rows) was considered
but not selected because it does not offer a loan-origination time axis for
the planned out-of-time evaluation. **Statlog German Credit Data** (UCI; 1,000
rows) was also considered but is too small for the planned temporal,
high-dimensional comparison. Public studies and notebooks exist for Lending
Club, but specific benchmark values have not yet been verified against primary
sources; Module 2 must record sourced, comparable figures before citing them.

### 4.2 Known quality issues
- Many raw rows do not have one of the selected terminal labels. Across all
  terms and application types, 915,351 rows have another or missing status.
  After applying all three cohort filters (36-month term, individual
  application, terminal status), 1,004,500 rows remain; the maturity window
  (issued 2012-01…2015-12) brings the modelling cohort to 589,249.
- Resolved-outcome filtering creates censoring/selection concerns; recent
  vintages can be biased toward outcomes that resolved earlier.
- Many columns are sparse or structurally inapplicable (for example,
  second-applicant fields on individual loans); missingness is not necessarily
  random.
- The source spans multiple underwriting and economic periods, so population
  and default-rate drift are plausible and must be measured.
- The raw file contains identifiers and free-text or location fields that may
  identify people or act as sensitive-attribute proxies.
- Some fields encode events after origination or after repayment/default and
  would leak the outcome. The code maintains a leakage blacklist, which must be
  checked against the data dictionary.
- The `id` column was inferred as numeric in some CSV chunks and string in a
  later chunk; cohort loading now reads it consistently as a string before
  caching.
- The raw-data audit found no excess duplicate IDs, but did not scan for exact
  duplicate rows. Full-file missingness and constant-column profiles were
  measured; outlier counts and distribution checks are sample-based and do not
  establish that every extreme value is erroneous.

### 4.3 Ethical and legal considerations
Credit records are sensitive even when direct names are absent. The snapshot
includes geographic, employment and financial variables that may reveal or
proxy protected characteristics. We will exclude direct identifiers and
review candidate features for proxy and disparate-impact risks; this class
project cannot certify legal compliance or fairness for deployment. Because
the file contains only accepted loans, labels are subject to historical
underwriting selection and cannot be generalized to rejected applicants.
Access, storage and sharing must follow the dataset listing's terms and course
rules; the raw data remains local and is not included in the repository or
submission archive.

---

## 5. Problem formalisation

For each accepted 36-month individual loan with a resolved terminal outcome,
let \(X\) contain only reviewed attributes available at or before origination.
Let \(Y=1\) for `Charged Off` or `Default`, and \(Y=0\) for `Fully Paid`.
Estimate a score \(f(X)\) that ranks loans by their probability of a positive
outcome. Identifiers, target-construction fields, split fields, and
post-origination or post-outcome information are not model features. The
estimand is conditional on the selected accepted-loan cohort, not all loan
applicants.

\[
f: X_{\text{origination}} \longrightarrow
\widehat{\Pr}\!\left(Y=1 \mid X_{\text{origination}},
\text{accepted 36-month individual loan}\right)
\]

**Task type:** Binary classification with probability ranking.

**Primary metric:** Average precision (the project's chosen PR-curve summary),
because it reflects positive-class retrieval under the observed 14.03% class
prevalence. The random-ranking reference is the positive prevalence.

**Secondary metrics:** ROC-AUC; precision, recall and F1 at a threshold chosen
using validation data; Brier score and a reliability diagram if probability
calibration is evaluated. Module 2 must freeze the exact metric implementation
and evaluation protocol before fitting models.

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

Milestone 1 is complete when the group number is entered and all four members
have read and agreed to this document. The technical description above is
drafted from the current local snapshot. All four members' approvals and dates
below were reported by O on 2026-11-20; each member should verify their entry.

| Member | Date | Agreed |
|---|---|---|
| O | 2026-11-20 | ☒ |
| C | 2026-11-20 | ☒ |
| R | 2026-11-20 | ☒ |
| A | 2026-11-20 | ☒ |
