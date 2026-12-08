# CONTRIBUTIONS — Ownership Matrix

**Group 1 · ML-2026, ESILV · Major: Data & Artificial Intelligence**
**Members: O · C · R · A**

> Brief requirement: *"Clear Module Ownership: Divide the pipeline into 4 distinct
> modules (1 owner per student) documented in CONTRIBUTIONS.md."*
> Graded under criterion 3 (Reproducibility, 3 pts) — *"balanced workload in
> CONTRIBUTIONS.md"* — and it is the map the examiner uses to decide who to
> question about what during the individual defense.

---

## 0. Assignment at a glance

| Member | Module | Scope | Guideline steps |
|---|---|---|---|
| **O** | 1 | Data engineering & data quality | Step 1 · 2.1 |
| **C** | 2 | Validation protocol & baseline | Step 2.2 · 2.3 · 2.4 |
| **R** | 3 | AutoML pipeline v0.1 → v0.3 | Step 2.5 · 3.1–3.5 |
| **A** | 4 | Advanced algorithm & evaluation | Step 3.6 · 3.7 · 3.8 |

The modules are chained: **O → C → R → A**. O's cohort feeds C's protocol, which
feeds R's pipeline, which feeds A's comparison. Whoever is late blocks everyone
downstream, so the hand-off dates in `docs/09_BACKLOG.md` matter more than the
individual deadlines.

Swap freely if someone's interests fit better — but do it **now**, before work
starts, and update this table rather than letting the real split drift away
from the documented one.

---

## 1. Module detail

### Module 1 — Data Engineering & Data Quality · **O**

| | |
|---|---|
| Guideline steps | Step 1 · Step 2.1 |
| Code owned | `src/config.py`, `src/data/`, `src/features/` |
| Notebooks | `1.1_dataset_selection_and_scope`, `2.1_raw_data_analysis`, `2.2_preprocessing` |
| Docs owned | `00_PROJECT_CHARTER`, `01_DATA_DICTIONARY`, `02_DATA_QUALITY_REPORT`, `03_PREPROCESSING_RATIONALE` |
| Report sections | Business scope · Data description and exploration (missing values, imbalanced data, outliers) |
| Tests owned | `tests/test_preprocessing.py` |
| Hands off to | **C** — the cohort frame and the leakage blacklist |

**O's critical task:** the `available_at_decision` column of the data
dictionary. Classifying each variable as available before, at, or after the
decision is what protects the group from the 10/20 leakage cap. Do not delegate
it to an assistant — it is the judgement being graded, and the one an LLM gets
wrong.

**Defense questions to rehearse**
- Why is a given row excluded from the cohort, and what bias does that filter introduce?
- Is the missingness MCAR, MAR or MNAR — and what evidence supports your answer?
- Why median rather than mean imputation here?
- Which of your features are row-wise and which are fitted? Why does the distinction matter?

---

### Module 2 — Validation Protocol & Baseline · **C**

| | |
|---|---|
| Guideline steps | Step 2.2 · 2.3 · 2.4 |
| Code owned | `src/validation/`, `src/models/baseline.py` |
| Notebooks | `2.3_learning_testing_plan`, `2.4_baseline_and_calibration`, `2.5_sota_benchmarks` |
| Docs owned | `04_LEARNING_TESTING_PLAN`, `05_BASELINE_CARD`, `06_SOTA_BENCHMARKS` |
| Report sections | Problem formalisation · Data splitting for train/test · Comparison with the baseline |
| Tests owned | `tests/test_splits.py`, `tests/test_leakage.py` |
| Hands off to | **R** — the frozen protocol, the splits and the baseline numbers |

**C's critical task:** freezing the learning & testing plan **before** anyone
fits a model, and implementing the leakage guards so the rule is enforced by
code rather than by memory. A protocol decided after seeing results is not a
protocol.

**Defense questions to rehearse**
- Name the eight leakage vectors in doc 04 §5. Which apply here?
- What exactly is cross-validation leakage?
- What does "calibrated" mean, and why can a model have high AUC and poor calibration?
- Why this split and not a random one? Show the evidence.

---

### Module 3 — AutoML Pipeline v0.1 → v0.3 · **R**

| | |
|---|---|
| Guideline steps | Step 2.5 · Step 3.1–3.5 |
| Code owned | `src/automl/`, `src/models/classical.py`, `src/models/ensemble.py`, `src/utils/` |
| Notebooks | `2.6_automl_v0.1`, `3.1_limitations_of_v0.1`, `3.2_automl_v0.2_advanced`, `3.3_automl_v0.3_ensemble` |
| Docs owned | `07_EVALUATION_PROTOCOL`, `08_RISK_REGISTER`, `09_BACKLOG`, `10_LIMITATIONS_LOG` |
| Report sections | Presentation of your models · Implementation and hyperparameters · Limitations |
| Tests owned | `tests/test_reproducibility.py` |
| Hands off to | **A** — the search budget, the protocol and the v0.3 results to beat |

**R's critical task:** the versioning discipline. No v0.2 without a *measured*
limitation of v0.1 in `10_LIMITATIONS_LOG.md`. That log is what turns the
v0.1 → v0.4 sequence into a scientific argument instead of a list of models
tried at random. R also fixes the shared search budget every later version must
reuse.

**Defense questions to rehearse**
- Which limitation of v0.1 motivated v0.2? Show the evidence.
- What does the ensemble's combination rule actually receive as input?
- Why this hyperparameter budget, and was it equal across model families?
- What is the precision–recall trade-off at your operating point?

---

### Module 4 — Advanced Algorithm & Evaluation · **A**

| | |
|---|---|
| Guideline steps | Step 3.6 · 3.7 · 3.8 |
| Code owned | `src/models/deep.py`, `src/evaluation/`, `src/utils/plotting.py` |
| Notebooks | `3.4_automl_v0.4_deep_learning`, `4.1_final_comparison`, `4.2_report_figures` |
| Docs owned | `11_ALGORITHM_CARD_DL` |
| Report sections | Results (metrics, overfitting/underfitting/imbalance) · Discussion and conclusion |
| Tests owned | `tests/test_metrics.py` |
| Depends on | everyone — A scores the test set last, once |

**A's critical task:** two things, both high-stakes. First, early stopping must
read the **validation** split, never test — it raises no error, survives code
review, and inflates every number reported afterwards. Second, A owns the final
comparison, which means owning the honesty of the conclusion: if the intervals
overlap, the answer is "no detectable difference", not a winner.

**Defense questions to rehearse**
- Explain your algorithm without the paper in front of you.
- Which hyperparameter would you change first, and what would it do?
- Why does a monotone calibration method leave AUC unchanged?
- What would happen under covariate shift?

---

## 2. Shared responsibilities

| Item | O | C | R | A |
|---|---|---|---|---|
| `README.md`, `requirements.txt` | review | review | review | review |
| Report — own sections | ✔ | ✔ | ✔ | ✔ |
| Report — full proofread (English!) | ✔ | ✔ | ✔ | ✔ |
| `PROMPT_LOG.md` | **≥1 entry** | **≥1 entry** | **≥1 entry** | **≥1 entry** |
| `AI_AUDIT.md` | **≥1 entry** | **≥1 entry** | **≥1 entry** | **≥1 entry** |
| Code review | reviews C | reviews R | reviews A | reviews O |

The review cycle O → C → R → A → O means nobody reviews their own upstream
dependency, and everyone reads code they did not write — which is also the best
preparation for the statistical-rigor questions at the defense.

---

## 3. Workload balance

Update as you go. An honest, slightly uneven table beats a suspiciously perfect one.

| Member | Module | Commits | PRs reviewed | Approx. hours | Main contributions |
|---|---|---|---|---|---|
| O | 1 | 8 (main, no merges, 2026-12-09) | 2 PRs merged (#1, #2; git) | not recorded | Cohort construction and filter audit; data dictionary with point-in-time review; data-quality report; preprocessing rationale and allowlist-based feature selection; notebooks 1.1, 2.1, 2.2; Module 1 figures and report sections (Business Scope, Data description) |
| C | 2 | 6 (main, no merges, 2026-11-27) | 4 PRs merged (git) | not recorded | `docs/04`, `docs/05`, `docs/06` (three benchmarks verified against full text), `src/validation/*`, `src/models/baseline.py`, notebooks 2.3–2.5, report Formalisation, data splitting and the leakage table; P-2, A-2, A-7 |
| R | 3 | 24 (main, no merges, 2026-11-27) | 17 PRs merged (git) | not recorded | AutoML v0.1–v0.3 (`src/automl/{pipeline,experiment,v0_1,v0_2,v0_3}.py`, `src/models/{classical,ensemble}.py`, `src/utils/io.py`); the grid-search and feature-selection checks; docs 07–10; notebooks 2.6, 3.1–3.3; report Algorithm description, Limitations and Algorithm implementation; P-3, A-3 |
| A | 4 | 31 | #23 (self-review; R reviews A per §2) | ~30 | Repository scaffolding; `src/evaluation/*` (metrics, calibration, diagnostics) and `src/utils/plotting.py`; FT-Transformer from scratch in `src/models/deep.py` + `src/automl/v0_4.py`; the v0.4 run (4 runs × 2 feature sets) and `docs/11_ALGORITHM_CARD_DL.md`; `docs/10` v0.4 section (L4.1–L4.8); the single test scoring via `scripts/run_final_test.py` and its validation rehearsals; `scripts/report_figures.py` and `scripts/report_numbers.py`; notebooks 3.4, 4.1, 4.2; the week-1, week-2, week-3 and week-4 deliverables; report sections Results and Discussion; the 2026-11-25 audit of modules 1–2; governance entries P-4, A-4, A-6 |

---

## 4. Anti-penalty checklist

Failing to author at least one entry in **both** governance files costs
**−2 points individually**. Tick when written and signed.

| Member | `PROMPT_LOG.md` | Suggested topic | `AI_AUDIT.md` | Suggested area |
|---|---|---|---|---|
| **O** | ☒ P-1, P-5 | feature engineering & leakage prevention | ☒ A-1, A-5 | preprocessing / cohort construction |
| **C** | ☒ P-2 | statistical test selection & assumption checking | ☒ A-2, A-7 | splitting, leakage, assumptions |
| **R** | ☒ P-3 | model selection, tuning, metric choice | ☒ A-3 | metric choice, comparison fairness |
| **A** | ☒ P-4 | the out-of-course algorithm | ☒ A-4, A-6 | early-stopping leakage, hallucinated API |

---

## 5. Git workflow

```bash
git checkout -b module-1-data-audit     # or module-2-…, module-3-…, module-4-…
# work, commit in small steps
git push -u origin module-1-data-audit
# open a PR, your assigned reviewer approves, then merge
```

- Never commit directly to `main`.
- Run `nbstripout --install` once per clone, or notebook diffs become unusable.
- Run `pytest -q` before every push.
- Branch names: `module-<n>-<short-topic>`.


---

## Commit record (measured, `git shortlog -sne --all`, 2026-11-25)

| Member | Git identity | Commits | Authored content |
|---|---|---:|---|
| O | Khadraouix | 9 | `docs/00`–`03`, `src/data/*`, `src/features/*`, notebooks 1.1 / 2.1 / 2.2, `src/utils/plotting.py`, P-1, P-5, A-1 and A-5 |
| C | Clement Samson / clementsmsn92 | 7 (3 with content) | `docs/04`, `docs/05`, `src/validation/*`, `src/models/baseline.py`, `tests/test_{baseline,splits,leakage}.py` |
| A | aydi26 | 41 | scaffolding; `src/evaluation/*`, `src/utils/plotting.py`, `src/models/deep.py`, `src/automl/v0_4.py`; `docs/11` and the v0.4 half of `docs/10`; the single test scoring and the report scripts; notebooks 3.4 / 4.1 / 4.2; the four weekly deliverables and the report's Results and Discussion; the 2026-11-25 audit; P-4, A-4, A-6 |
| R | Kuete Tiomela Richard / richardghostr | 29 | module 3 complete: `src/automl/{pipeline,v0_1,v0_2,v0_3}.py`, `src/models/{classical,ensemble}.py`, `src/utils/io.py`, `docs/07`, the v0.1–v0.3 sections of `docs/10`; P-3, A-3 |

An honest, slightly uneven table beats a suspiciously perfect one, and this one
is uneven: A carries roughly as many commits as the other three together,
partly because module 4 scores last and partly because the 2026-11-25 audit and
the four weekly write-ups landed there.

**Governance entries, as of 2026-11-30.** O has P-1, P-5, A-1 and A-5; C has
P-2, A-2 and A-7; R has P-3 and A-3; A has P-4, A-4 and A-6. Every member
has written at least one entry in both files, so the anti-penalty checklist
in §4 is complete and nothing is outstanding in this table.

*R's and C's own rows are theirs to expand; the summaries above are read from
the merged PRs and the files' owner headers, not written on their behalf.*
