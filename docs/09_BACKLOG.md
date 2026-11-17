# 09 — Prioritised Backlog

> **Milestone 3 · Owner: Module 3**
> Covers *Step 2.5 — "a prioritized plan for the remaining work"*.

The guidelines ask for a **prioritised** plan, not a list. Every item carries an
expected value and a cost, and the order follows from them.

---

## 1. Prioritisation rule

*TODO — State the rule you apply, e.g. "highest expected marks per hour, with
anything that de-risks a cap or a penalty taken first regardless of effort".*

Worth remembering when ranking: the rubric gives **0 points for model
performance**. 14 of 20 group points are governance, auditing, reproducibility
and writing. An hour spent catching a leak is worth more than an hour spent
chasing the third decimal of a score.

| Priority | Meaning |
|---|---|
| P0 | Blocks a milestone, or prevents a penalty / grade cap |
| P1 | Directly graded by a rubric criterion |
| P2 | Improves quality, not individually graded |
| P3 | Nice to have, drop without regret |

---

## 2. Backlog

| ID | Task | Rubric link | P | Est. (h) | Owner | Depends on | Status |
|---|---|---|---|---|---|---|---|
| B01 | Fill `00_PROJECT_CHARTER.md` | Milestone 1 · 15 % | P0 | | M1 | — | ☐ |
| B02 | Complete the data dictionary incl. availability-at-decision | Milestone 2, leakage cap | P0 | | M1 | B01 | ☐ |
| B03 | Freeze `04_LEARNING_TESTING_PLAN.md` | leakage cap | P0 | | M2 | B02 | ☐ |
| B04 | Implement the leakage guards and their tests | criterion 2 · 5 pts | P0 | | M2 | B03 | ☐ |
| B05 | Data quality report | Milestone 2 · 25 % | P1 | | M1 | B02 | ☐ |
| B06 | Preprocessing + written justifications | Milestone 2 · 25 % | P1 | | M1 | B05 | ☐ |
| B07 | Baseline + calibration | Milestone 2 · 25 % | P1 | | M2 | B06 | ☐ |
| B08 | Verified SOTA benchmarks (≥3) | Step 2.4 | P1 | | M2 | B01 | ☐ |
| B09 | AutoML v0.1 | Step 2.5 | P1 | | M3 | B07 | ☐ |
| B10 | Evaluation protocol frozen | criterion 6 · 3 pts | P0 | | M3 | B03 | ☐ |
| B11 | Limitations of v0.1 | Step 3.1 | P1 | | M3 | B09 | ☐ |
| B12 | AutoML v0.2 — advanced algorithms | Step 3.2 | P1 | | M3 | B11 | ☐ |
| B13 | AutoML v0.3 — ensemble | Step 3.5 | P1 | | M3 | B12 | ☐ |
| B14 | Out-of-course algorithm + paper card | Step 3.6–3.7 | P1 | | M4 | B13 | ☐ |
| B15 | AutoML v0.4 — implementation and comparison | Step 3.8 | P1 | | M4 | B14 | ☐ |
| B16 | 4–6 `PROMPT_LOG.md` entries (≥1 per member) | criterion 1 · 4 pts | P0 | | all | — | ☐ |
| B17 | ≥4 `AI_AUDIT.md` entries (≥1 per member) | criterion 2 · 5 pts | P0 | | all | — | ☐ |
| B18 | Report in English, LaTeX | criterion 4 · 2 pts + bonus | P1 | | all | B15 | ☐ |
| B19 | Compliance check + archive | criterion 3 · 3 pts, −2 penalty | P0 | | all | B18 | ☐ |
| B20 | Oral defense rehearsal, per module | Part B · 6 pts | P0 | | all | B15 | ☐ |

*TODO — Fill estimates and owners, then re-sort by priority. Add your own items.*

---

## 3. Critical path

*TODO — Which chain determines the finish date? B01 → B02 → B03 → B04 → B07 →
B09 → B12 → B15 → B18 → B19 is the likely answer. Anything on it that slips
slips the whole project; anything off it can absorb delay.*

---

## 4. Explicitly dropped

*TODO — What you decided not to do, and why. Naming the cut is better than
leaving it ambiguous, and it answers "why didn't you try X?" at the defense.*

| Item | Why dropped |
|---|---|
| *TODO* | |

---

## 5. Weekly review

| Week | Planned | Done | Carried over | Blocker |
|---|---|---|---|---|
| W1 | | | | |
| W2 | | | | |
| W3 | | | | |
| W4 | | | | |
