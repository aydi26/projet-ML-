# Assessment Milestones

Source: *Project-Guidelines-ML-2026.pdf*, slide 29 (Table 1).
Kick-off announced for **2026-11-09**, one week to fix business objectives and scope.

> ⚠️ The PDF gives week numbers, not calendar dates. The dates below are deduced
> from the 09/11/2026 kick-off. **Have them confirmed by the instructor** before
> planning around them.

| # | Milestone | Deadline | Assessment criteria | Weight |
|---|-----------|----------|---------------------|--------|
| 1 | Project Definition and Dataset Selection | Week 1 — 09→16 Nov | Relevance of the topic, clarity of the problem statement, quality and suitability of the selected dataset | **15 %** |
| 2 | Data Preparation and Baseline | Week 2 — 17→23 Nov | Quality of data preprocessing, justification of the baseline model, implementation and initial evaluation | **25 %** |
| 3 | Model Development and Experiments | Week 3 — 24→30 Nov | Relevance of the selected models, experimental methodology, comparison with the baseline and analysis of results | **30 %** |
| 4 | Final Report and Presentation | Week 4 — 01→07 Dec | Quality of the final results, interpretation, critical analysis, clarity of the report and oral presentation | **30 %** |

---

## Milestone 1 — Project Definition and Dataset Selection · 15 %

**Status: ☑ delivered.** Charter, data dictionary, quality report, notebook 1.1 and
`report/Week1_Project_Specification.pdf` are written; the snapshot is checksummed.

| Deliverable | File | Owner |
|---|---|---|
| Business case, objectives, scope | `docs/00_PROJECT_CHARTER.md` | O |
| Dataset justification and provenance | `docs/00_PROJECT_CHARTER.md` §4 | O |
| Variable inventory | `docs/01_DATA_DICTIONARY.md` | O |
| First look at the data | `notebooks/step1_kickoff/1.1_dataset_selection_and_scope.ipynb` | O |
| Ownership matrix filled in | `ai_governance/CONTRIBUTIONS.md` | all |

**Exit criteria** — tick before moving on:
- [ ] The problem statement fits in three sentences and names the decision being automated.
- [ ] The link to the Data & AI major is explicit.
- [ ] Dataset source, snapshot date, licence and size are recorded.
- [ ] The four module owners are named and have agreed.

---

## Milestone 2 — Data Preparation and Baseline · 25 %

**Status: ◐ in progress.** Split protocol frozen and corrected (maturity window added
2026-11-25); preprocessing and leakage guards implemented. Baseline re-fitted on the corrected split (validation average precision 0.2095, loses to
the Lending Club grade 0.2309 — see `docs/05`). Open: `docs/06` still has no verified
benchmark entry, and notebooks 2.3-2.5 are still TODO stubs although docs 04-05 are written.

Covers Step 2, points 1 to 4 of the guidelines.

| Deliverable | File | Owner |
|---|---|---|
| Quality, statistics, imbalance, correlation | `docs/02_DATA_QUALITY_REPORT.md` | O |
| Preprocessing **with justifications** | `docs/03_PREPROCESSING_RATIONALE.md` | O |
| Learning & testing plan (overfit / underfit / leakage) | `docs/04_LEARNING_TESTING_PLAN.md` | C |
| Baseline + calibration justification | `docs/05_BASELINE_CARD.md` | C |
| State-of-the-art benchmarks | `docs/06_SOTA_BENCHMARKS.md` | C |
| Notebooks 2.1 → 2.5 | `notebooks/step2_standard_solutions/` | O (2.1–2.2), C (2.3–2.5) |

**Exit criteria:**
- [ ] Every preprocessing step has a written reason, not just a line of code.
- [ ] The split protocol is decided, documented and enforced by a test.
- [ ] A baseline number exists and is reproducible from a clean clone.
- [ ] At least three published benchmark figures are recorded with their source.

---

## Milestone 3 — Model Development and Experiments · 30 %

**Status: ☐ not started.**

Covers Step 2 point 5 and all of Step 3.

| Deliverable | File | Owner |
|---|---|---|
| AutoML v0.1 (standard) | `src/automl/v0_1.py`, notebook 2.6 | R |
| Evaluation protocol | `docs/07_EVALUATION_PROTOCOL.md` | R |
| Risks and failure modes | `docs/08_RISK_REGISTER.md` | R |
| Prioritised plan for remaining work | `docs/09_BACKLOG.md` | R |
| Limitations of each version | `docs/10_LIMITATIONS_LOG.md` | R |
| AutoML v0.2 (advanced) and v0.3 (ensemble) | `src/automl/`, notebooks 3.1→3.3 | R |
| Out-of-course algorithm + paper | `docs/11_ALGORITHM_CARD_DL.md`, notebook 3.4 | A |

**Exit criteria:**
- [ ] Each version states the limitation of the previous one that motivated it.
- [ ] The ensemble (Step 3.5) and the out-of-course algorithm (Step 3.6) are two
      **distinct** deliverables — one cannot count as both.
- [ ] The out-of-course algorithm is justified by a citable paper you have read.
- [ ] Every model is compared against the baseline on the same protocol.

---

## Milestone 4 — Final Report and Presentation · 30 %

**Status: ☐ not started.**

| Deliverable | File | Owner |
|---|---|---|
| Final comparison and figures | notebooks 4.1, 4.2 | A |
| Report (English, LaTeX) | `report/latex/main.tex` → `report/Report_Group_XX.pdf` | all |
| 4–6 constrained prompts | `ai_governance/PROMPT_LOG.md` | all (≥1 each) |
| ≥4 audited AI flaws | `ai_governance/AI_AUDIT.md` | all (≥1 each) |
| Compliant archive | `python scripts/make_submission.py --group XX` | all |

**Exit criteria:**
- [ ] `python scripts/check_compliance.py` passes with no error.
- [ ] The report is in **English** (otherwise the grade is divided by 2).
- [ ] Results are reported with uncertainty, not bare point estimates.
- [ ] Each student can explain every line of their own module.

---

## Grading recap (brief, /20)

| Part | Criterion | Points |
|---|---|---|
| A — group | Prompt Guardrails (`PROMPT_LOG.md`) | 4 |
| A — group | Error Auditing (`AI_AUDIT.md` & code) | 5 |
| A — group | Reproducibility (archive & code) | 3 |
| A — group | Scientific Report | 2 |
| B — individual | Code Ownership (own module) | 3 |
| B — individual | Statistical Rigor (live Q&A) | 3 |

**Penalties:** undisclosed AI use −4 · uncaught data leakage caps the technical
grade at 10/20 · missing individual governance entry −2 · non-compliant
archive −2 · report not in English ÷2.

**Bonus:** report written in LaTeX +1 to +2.
