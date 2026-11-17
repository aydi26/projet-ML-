# 08 — Risk Register & Failure Modes

> **Milestone 3 · Owner: Module 3**
> Covers *Step 2.5 — "define your evaluation protocol, risks and failure modes"*.
> Feeds the report sections **Limitations** and **Discussion**.

Two different things live here, and the guidelines ask for both:

- **Project risks** — what could stop you delivering by Milestone 4.
- **Model failure modes** — how the model breaks once it works.

---

## 1. Project risks

Scoring: likelihood × impact, each 1 (low) to 3 (high).

| # | Risk | Lik. | Imp. | Score | Mitigation | Owner | Status |
|---|---|---|---|---|---|---|---|
| R1 | Data download or access fails | | | | | | ☐ |
| R2 | Compute too slow for the chosen models | | | | | | ☐ |
| R3 | Leakage discovered late, invalidating results | | | | | | ☐ |
| R4 | A member falls behind, blocking the chain | | | | | | ☐ |
| R5 | Merge conflicts on notebooks | | | `nbstripout --install` on every clone | | ☐ |
| R6 | Report not finished in time | | | | | | ☐ |
| R7 | Environment differs between members | | | pinned `requirements.txt`, shared venv procedure | | ☐ |
| R8 | *TODO add your own* | | | | | | ☐ |

*TODO — Fill the scores. R3 deserves attention: discovering leakage in week 4
means re-running every experiment, and the brief caps the grade at 10/20 if it
goes uncaught.*

---

## 2. Model failure modes

> *Step 2.5 asks for failure modes explicitly, and criterion 6 of the brief
> grades whether you can "accurately predict pipeline behaviour under live
> perturbations (covariate shift, outliers, violated assumptions)". Prepare
> these answers now, not the night before the defense.*

| # | Failure mode | Why it would happen here | Expected symptom | Detection | Mitigation |
|---|---|---|---|---|---|
| F1 | **Covariate shift** — input distribution moves | *TODO* | performance decays on later data | monitor per-period metric | retrain window, drift test |
| F2 | **Concept drift** — the input→target relationship changes | *TODO* | stable inputs, degraded accuracy | per-period calibration | periodic refit |
| F3 | **Label shift** — the base rate moves | *TODO* | calibration breaks, ranking survives | track positive rate | recalibrate |
| F4 | **Outliers at inference** | *TODO* | extreme or nonsensical predictions | input range checks | clipping, rejection |
| F5 | **Unseen categories** | *TODO* | crash, or silent fallback | encoder `<UNK>` counter | explicit unknown handling |
| F6 | **Missing field at inference** | *TODO* | imputed value far from reality | nullability contract | required-field check |
| F7 | **Over-confidence** | *TODO* | good AUC, bad Brier / ECE | reliability diagram | calibration |
| F8 | **Violated statistical assumptions** | *TODO* | invalid p-values, unstable coefficients | assumption checks | non-parametric fallback |
| F9 | **Feedback loop** — the model changes the data it later sees | *TODO* | apparent improvement, real degradation | hold out a random control | — |
| F10 | **Selection bias** — training population ≠ deployment population | *TODO* | good offline, poor in production | compare distributions | reweighting, reject inference |

### 2.1 Stress tests actually run

*TODO — Do not just list the failure modes: simulate the cheap ones. Perturb a
feature, inject missingness, evaluate on the oldest vs newest slice, and record
what happened. A measured degradation curve is a far better defense answer than
a prediction.*

| Test | Perturbation | Expected | Observed |
|---|---|---|---|
| *TODO* | | | |

---

## 3. Assumptions that could be wrong

| # | Assumption | If false, what breaks | How we checked |
|---|---|---|---|
| A1 | Observations are independent | | |
| A2 | The label is correct and consistently defined | | |
| A3 | Train and deployment populations match | | |
| A4 | *TODO* | | |

---

## 4. Ethical risks

*TODO — Relevant whenever decisions affect people. Even with protected
attributes removed, proxies survive: geography, employment, income. Consider
measuring performance parity across available groups and stating the limitation
honestly if you cannot.*

| Risk | Affected group | Mitigation or acknowledged limitation |
|---|---|---|
| *TODO* | | |
