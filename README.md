# ML-2026 Project — Group 1

**ESILV · Machine Learning 2026 · N. Mellouli · Major: Data & Artificial Intelligence**

| | |
|---|---|
| **Topic** | Credit-risk scoring: predicting default at origination on 36-month consumer loans |
| **Dataset** | Lending Club accepted loans 2007–2018Q4 — cohort of 589,249 matured 36-month individual loans, 14.03 % default |
| **Team** | Oussama (1) · Clément (2) · Richard (3) · Adrian (4) |
| **Deadline** | Milestone 4 — see `docs/MILESTONES.md` |

---

## Quick start

```bash
git clone https://github.com/aydi26/projet-ML-.git
cd projet-ML-

python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt

nbstripout --install              # once per clone — see "Team workflow"
python scripts/download_data.py   # needs a Kaggle API token
pytest -q
python scripts/check_compliance.py
jupyter lab
```

Then work through the notebooks in order: `step1` → `step2` → `step3` → `step4`.

---

## Where everything is

```
docs/                 one document per instruction in the guidelines
  00_PROJECT_CHARTER        Step 1  business case, scope, dataset justification
  01_DATA_DICTIONARY        Step 2.1  define variables + availability audit
  02_DATA_QUALITY_REPORT    Step 2.1  quality, imbalance, correlation, reduction
  03_PREPROCESSING_RATIONALE Step 2.1 preprocessing WITH justifications
  04_LEARNING_TESTING_PLAN  Step 2.2  overfitting / underfitting / leakage
  05_BASELINE_CARD          Step 2.3  baseline + calibration
  06_SOTA_BENCHMARKS        Step 2.4  state-of-the-art, verified
  07_EVALUATION_PROTOCOL    Step 2.5  metrics, equal budget, decision rule
  08_RISK_REGISTER          Step 2.5  risks and failure modes
  09_BACKLOG                Step 2.5  prioritised plan
  10_LIMITATIONS_LOG        Step 3.1  limitations of each version
  11_ALGORITHM_CARD_DL      Step 3.6-3.7  out-of-course algorithm + paper
  MILESTONES                the four graded checkpoints
  MEETING_LOG               team decisions

notebooks/            step1_kickoff · step2_standard_solutions
                      step3_improved_automl · step4_synthesis
src/                  data · features · validation · models · automl
                      · evaluation · utils
experiments/          configs/ (committed) · results/ (gitignored)
tests/                leakage, splits, preprocessing, metrics, baseline, cohort,
                      plotting, reproducibility, compliance
report/               latex/ · figures/ · Report_Group_XX.pdf
ai_governance/        CONTRIBUTIONS · PROMPT_LOG · AI_AUDIT · prompts/
scripts/              download_data · run_baseline · run_automl · make_submission
                      · check_compliance
```

The top level contains the four names the brief requires
(`requirements.txt`, `notebooks/`, `report/`, `ai_governance/`), so building the
submission is a copy rather than a reorganisation.

---

## The four modules

Full detail, including rehearsal questions for the oral: `ai_governance/CONTRIBUTIONS.md`.

| Module | Scope | Steps | Owner |
|---|---|---|---|
| 1 | Data engineering & data quality | 1 · 2.1 | **O** |
| 2 | Validation protocol & baseline | 2.2 · 2.3 · 2.4 | **C** |
| 3 | AutoML pipeline v0.1 → v0.3 | 2.5 · 3.1–3.5 | **R** |
| 4 | Advanced algorithm & evaluation | 3.6 · 3.7 · 3.8 | **A** |

The modules are chained **O → C → R → A**: each one consumes the previous one's
output, so a delay propagates downstream. Review cycle is O → C → R → A → O, so
nobody reviews their own upstream dependency.

---

## Team workflow

**Branch per module.** Never commit to `main`.

```bash
git checkout -b module-1-data-audit
git push -u origin module-1-data-audit
# open a PR, one teammate reviews, then merge
```

**Strip notebook outputs.** `nbstripout --install` once per clone, or every run
produces a multi-thousand-line diff and merge conflicts on base64 images.

**Before every push:** `pytest -q`.

---

## Grading (/20)

| Part | Criterion | Pts |
|---|---|---|
| A | Prompt Guardrails (`PROMPT_LOG.md`) | 4 |
| A | Error Auditing (`AI_AUDIT.md` & code) | 5 |
| A | Reproducibility (archive & code) | 3 |
| A | Scientific Report | 2 |
| B | Code Ownership (your own module) | 3 |
| B | Statistical Rigor (live Q&A) | 3 |

**Note what is absent from that table: model performance.** Fourteen of the
twenty group points are governance, auditing, reproducibility and writing. An
hour spent catching a leak is worth more than an hour chasing the third decimal
of a score.

**Penalties** — undisclosed AI use −4 · uncaught data leakage caps the technical
grade at 10/20 · missing individual governance entry −2 · non-compliant archive
−2 · report not in English ÷2.
**Bonus** — LaTeX report +1/+2.

---

## The three rules that protect the grade

1. **Nothing is fitted before the split.** Imputers, scalers, encoders,
   selectors and resamplers all live inside the Pipeline. `tests/` enforces it.
2. **The test set is scored once**, after every selection decision is frozen.
   Early stopping, thresholds and calibration are fitted on validation.
3. **Disclose AI use.** It is explicitly permitted as an accelerator; omitting
   it costs 4 points. Disclosure costs nothing.

---

## Submission

```bash
python scripts/check_compliance.py --strict
python scripts/make_submission.py --group XX
```

The second refuses to build a non-compliant archive. That is the point.
