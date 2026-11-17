# CONTRIBUTIONS — Ownership Matrix

**Group XX · ML-2026, ESILV · Major: Data & Artificial Intelligence**

> Brief requirement: *"Clear Module Ownership: Divide the pipeline into 4 distinct
> modules (1 owner per student) documented in CONTRIBUTIONS.md."*
> Graded under criterion 3 (Reproducibility, 3 pts) — *"balanced workload in
> CONTRIBUTIONS.md"* — and it is the map the examiner uses to decide who to
> question about what during the individual defense.

**Fill in the four names before the first commit.**

---

## 1. Module ownership

### Module 1 — Data Engineering & Data Quality
**Owner:** *TODO*

| | |
|---|---|
| Guideline steps | Step 1 · Step 2.1 |
| Code owned | `src/data/`, `src/features/` |
| Notebooks | `1.1_dataset_selection_and_scope`, `2.1_raw_data_analysis`, `2.2_preprocessing` |
| Docs owned | `00_PROJECT_CHARTER`, `01_DATA_DICTIONARY`, `02_DATA_QUALITY_REPORT`, `03_PREPROCESSING_RATIONALE` |
| Report sections | Business scope · Data description and exploration (missing values, imbalanced data, outliers) |
| Tests owned | `tests/test_preprocessing.py` |

**Defense questions to rehearse**
- Why is a given row excluded from the cohort, and what bias does that filter introduce?
- Is the missingness MCAR, MAR or MNAR — and what evidence supports your answer?
- Why median rather than mean imputation here?
- Which of your features are row-wise and which are fitted? Why does the distinction matter?

---

### Module 2 — Validation Protocol & Baseline
**Owner:** *TODO*

| | |
|---|---|
| Guideline steps | Step 2.2 · 2.3 · 2.4 |
| Code owned | `src/validation/`, `src/models/baseline.py` |
| Notebooks | `2.3_learning_testing_plan`, `2.4_baseline_and_calibration`, `2.5_sota_benchmarks` |
| Docs owned | `04_LEARNING_TESTING_PLAN`, `05_BASELINE_CARD`, `06_SOTA_BENCHMARKS` |
| Report sections | Problem formalisation · Data splitting for train/test · Comparison with the baseline |
| Tests owned | `tests/test_splits.py`, `tests/test_leakage.py` |

**Defense questions to rehearse**
- Name the eight leakage vectors in doc 04 §5. Which apply here?
- What exactly is cross-validation leakage?
- What does "calibrated" mean, and why can a model have high AUC and poor calibration?
- Why this split and not a random one? Show the evidence.

---

### Module 3 — AutoML Pipeline v0.1 → v0.3
**Owner:** *TODO*

| | |
|---|---|
| Guideline steps | Step 2.5 · Step 3.1–3.5 |
| Code owned | `src/automl/`, `src/models/classical.py`, `src/models/ensemble.py` |
| Notebooks | `2.6_automl_v0.1`, `3.1_limitations_of_v0.1`, `3.2_automl_v0.2_advanced`, `3.3_automl_v0.3_ensemble` |
| Docs owned | `07_EVALUATION_PROTOCOL`, `08_RISK_REGISTER`, `09_BACKLOG`, `10_LIMITATIONS_LOG` |
| Report sections | Presentation of your models · Implementation and hyperparameters · Limitations |
| Tests owned | `tests/test_reproducibility.py` |

**Defense questions to rehearse**
- Which limitation of v0.1 motivated v0.2? Show the evidence.
- What does the ensemble's combination rule actually receive as input?
- Why this hyperparameter budget, and was it equal across model families?
- What is the precision–recall trade-off in your operating point?

---

### Module 4 — Advanced Algorithm & Evaluation
**Owner:** *TODO*

| | |
|---|---|
| Guideline steps | Step 3.6 · 3.7 · 3.8 |
| Code owned | `src/models/deep.py`, `src/evaluation/` |
| Notebooks | `3.4_automl_v0.4_deep_learning`, `4.1_final_comparison`, `4.2_report_figures` |
| Docs owned | `11_ALGORITHM_CARD_DL` |
| Report sections | Results (metrics, overfitting/underfitting/imbalance) · Discussion and conclusion |
| Tests owned | `tests/test_metrics.py` |

**Defense questions to rehearse**
- Explain your algorithm without the paper in front of you.
- Which hyperparameter would you change first, and what would it do?
- Why does a monotone calibration method leave AUC unchanged?
- What would happen under covariate shift?

---

## 2. Shared responsibilities

| Item | Everyone |
|---|---|
| `README.md`, `requirements.txt` | review |
| Report (English, LaTeX) | own sections + full proofread |
| `PROMPT_LOG.md` | **≥1 entry each** |
| `AI_AUDIT.md` | **≥1 entry each** |
| Code review | every PR reviewed by one teammate |

---

## 3. Workload balance

Update as you go. An honest, slightly uneven table beats a suspiciously perfect one.

| Owner | Module | Commits | PRs reviewed | Approx. hours | Main contributions |
|---|---|---|---|---|---|
| *TODO* | 1 | | | | |
| *TODO* | 2 | | | | |
| *TODO* | 3 | | | | |
| *TODO* | 4 | | | | |

---

## 4. Anti-penalty checklist

Failing to author at least one entry in **both** governance files costs
**−2 points individually**.

| Owner | `PROMPT_LOG.md` entry ID | `AI_AUDIT.md` entry ID |
|---|---|---|
| Module 1 | ☐ P-__ | ☐ A-__ |
| Module 2 | ☐ P-__ | ☐ A-__ |
| Module 3 | ☐ P-__ | ☐ A-__ |
| Module 4 | ☐ P-__ | ☐ A-__ |

---

## 5. Git workflow

```bash
git checkout -b module-1-data-audit
# work, commit in small steps
git push -u origin module-1-data-audit
# open a PR, one teammate reviews, then merge
```

- Never commit directly to `main`.
- Run `nbstripout --install` once per clone, or notebook diffs become unusable.
- Run `pytest -q` before every push.
