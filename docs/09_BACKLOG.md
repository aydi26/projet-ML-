# 09 — Prioritised Backlog

> **Milestone 3 · Owner: Module 3**
> Covers *Step 2.5 — "a prioritized plan for the remaining work"*.

The guidelines ask for a **prioritised** plan, not a list. Every item carries an
expected value and a cost, and the order follows from them.

---

## 1. Prioritisation rule

**Rule applied:** anything that prevents a grade cap or a penalty is taken
first, whatever its cost (P0); then the items a rubric criterion grades directly,
in the order the module chain needs them (P1); quality work only once both are
covered. Within a priority, the item that unblocks a downstream module goes
first, because a late upstream module stalls everyone after it (O → C → R → A).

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
| B01 | Fill `00_PROJECT_CHARTER.md` | Milestone 1 · 15 % | P0 | | O | — | ☒ |
| B02 | Complete the data dictionary incl. availability-at-decision | Milestone 2, leakage cap | P0 | | O | B01 | ☒ |
| B03 | Freeze `04_LEARNING_TESTING_PLAN.md` | leakage cap | P0 | | C | B02 | ☑ |
| B04 | Implement the leakage guards and their tests | criterion 2 · 5 pts | P0 | | C | B03 | ☑ |
| B05 | Data quality report | Milestone 2 · 25 % | P1 | | O | B02 | ☒ |
| B06 | Preprocessing + written justifications | Milestone 2 · 25 % | P1 | | O | B05 | ☒ |
| B07 | Baseline + calibration | Milestone 2 · 25 % | P1 | | C | B06 | ☑ |
| B08 | Verified SOTA benchmarks (≥3) | Step 2.4 | P1 | | C | B01 | ☑ |
| B09 | AutoML v0.1 | Step 2.5 | P1 | | R | B07 | ☑ |
| B10 | Evaluation protocol frozen | criterion 6 · 3 pts | P0 | | R | B03 | ☑ |
| B11 | Limitations of v0.1 | Step 3.1 | P1 | | R | B09 | ☑ |
| B12 | AutoML v0.2 — advanced algorithms | Step 3.2 | P1 | | R | B11 | ☑ |
| B13 | AutoML v0.3 — ensemble | Step 3.5 | P1 | | R | B12 | ☑ |
| B14a | Algorithm card §1–3: choose the algorithm, read the paper, explain it | Step 3.6–3.7 | P1 | | A | — | ☑ |
| B14b | Algorithm card §4: tie the choice to a measured limitation | Step 3.1 · 3.6 | P1 | | A | B13 | ☑ |
| B15 | AutoML v0.4 — implementation and comparison | Step 3.8 | P1 | | A | B14b | ☑ |
| B21 | `src/evaluation/` — metrics, calibration, diagnostics | criterion 4 · 6 | P1 | | A | — | ☑ |
| B16 | 4–6 `PROMPT_LOG.md` entries (≥1 per member) | criterion 1 · 4 pts | P0 | | all | — | ◑ |
| B17 | ≥4 `AI_AUDIT.md` entries (≥1 per member) | criterion 2 · 5 pts | P0 | | all | — | ◑ |
| B18 | Report in English, LaTeX | criterion 4 · 2 pts + bonus | P1 | | all | B15 | ◐ |
| B19 | Compliance check + archive | criterion 3 · 3 pts, −2 penalty | P0 | | all | B18 | ☐ |
| B20 | Oral defense rehearsal, per module | Part B · 6 pts | P0 | | all | B15 | ☐ |
| B22 | Code review of module 4 by R (cycle O → C → R → A → O; PR #23 was merged without it) | criterion 5 | P1 | | R | B15 | ☐ |
| B23 | Record the module-4 critiques of module 3 (L4.6 floor) in doc 10 | criterion 2 | P2 | | R | B15 | ☑ |

Status: ☐ not started · ◐ in progress · ◑ mostly done · ☑ done

Statuses updated 2026-11-27 from the repository: B04 from `tests/test_leakage.py`,
B07 from `docs/05`, B14–B15 and B21 from `docs/11` and `src/evaluation/`, B16–B17
from `scripts/check_compliance.py` (P-2 and A-2 still open). B03 and B08 were
marked ☑ after the doc 04 corrections and verified benchmark completion.

**Effort estimates were not recorded at planning time**, and the column is left
empty rather than filled after the fact: a retrospective estimate would only
restate the hours spent. The hours actually spent are in `CONTRIBUTIONS.md` §3.

### Note on B14, added 2026-11-18

B14 was originally one blocked item. That was a modelling error: the two halves
have different dependencies.

- **B14a** (choose the algorithm, read the paper, explain the mechanism) depends
  only on the task type, which was fixed at kick-off. It is unblocked from day one.
- **B14b** (tie the choice to a *measured* limitation of v0.3) genuinely depends
  on v0.3 existing, because Step 3.1 requires the motivation to be measured
  rather than plausible.

Splitting them lets module 4 work in parallel with the upstream chain instead of
idling. Look for the same split elsewhere: an item is often only half-blocked.

### Note on B21, added 2026-11-18

`src/evaluation/` was missing from the backlog entirely. It depends only on
`(y_true, y_prob)` — no dataset, no cohort, no split — so it is unblocked from
day one and every later version needs it. `metrics.py`, `calibration.py` and the
two pure functions of `diagnostics.py` are implemented and tested;
`learning_curve`, `validation_curve` and `perturbation_test` need a fitted
estimator and stay blocked on module 3.

---

## 3. Critical path

**B01 → B02 → B03 → B04 → B07 → B09 → B11 → B12 → B13 → B14b → B15 → B18 → B19.**

This is the chain that actually set the dates. The 2026-11-25 audit reopened B03
(D-5 moved the split), so B07 was refitted that day and module 3 could only
start once it was; B09, B12 and B13 then ran on 2026-11-26, and v0.4 on
2026-11-27. Off the path, B14a, B21 and B08 absorbed delay: B14a and B21 were
done before their module's inputs existed, which is why v0.4 started the day
after v0.3 closed.

---

## 4. Explicitly dropped

Naming the cut answers "why didn't you try X?" at the defense.

| Item | Why dropped |
|---|---|
| Kernel SVM | Cost quadratic in the 306,462 training rows; the equal-budget rule forbids giving it fewer trials (doc 07 §2.1) |
| L1 penalties in the v0.1 search spaces | 30–49 s per fit against about 2 s for L2, for the same validation AP (0.2088 vs 0.2086) |
| XGBoost, HistGradientBoosting | Same mechanism as LightGBM (gradient-boosted trees), slower in the timing screen; a third booster would add no diversity (`src/models/classical.py`) |
| Class weighting | Reweighting moves the intercept and distorts the probabilities that calibration and the Brier score read; imbalance is handled in the metric (AP with its chance level), and changing it for one family only would break the comparison (`src/models/classical.py`, doc 07 §2) |
| Re-tuning the members inside the v0.3 ensemble | Would give v0.3 a search budget the other versions did not have |
| Tuning the stacker on validation | Would leave no clean block to report v0.3 on (L3.2) |
| Reject inference | The file holds accepted loans only; out of scope since week 1 (doc 08 F10) |
| Using `grade` and `int_rate` as features | They are the lender's own scorecard; kept as references to beat (report, Threats to validity) |

---

## 5. Weekly review

| Week | Planned | Done | Carried over | Blocker |
|---|---|---|---|---|
| W1 (09→16 Nov) | Charter, dataset, module ownership | B01, B02 (dataset chosen, D-1 to D-4) | — | — |
| W2 (17→23 Nov) | Data audit, preprocessing, split, baseline | B05, B06; B03, B04, B07 in a first version | B07 refit | the first split (D-3) mixed censored and mature vintages, found by the audit |
| W3 (24→30 Nov) | AutoML v0.1–v0.4, week-3 report | D-5 split fix and baseline refit (25 Nov); B09–B13 (26 Nov); B14–B15, B21 (27 Nov) | B08, B16–B17 (Module 2 entries) | module 3 waited on the corrected split |
| W4 (01→07 Dec) | Single test scoring, report, archive, oral | test block scored once (27 Nov, ahead of the week) | B18–B20, B22 | — |
