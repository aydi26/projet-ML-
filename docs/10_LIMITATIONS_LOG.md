# 10 — Limitations Log (AutoML v0.1 → v0.4)

> **Milestone 3 · Owner: Module 3**
> Covers *Step 3.1 — "Define the limitation of the last version"*.
> Feeds the report sections **Limitations** and **Discussion**.

The guidelines version the AutoML pipeline deliberately: v0.2 exists **because**
v0.1 had a named limitation. This log is what makes the progression a scientific
argument rather than a sequence of models tried at random.

**The rule: no new version without a documented limitation of the previous one.**

---

## Template for each version

```markdown
## Version 0.N — <name>

**Released:** YYYY-MM-DD   **Owner:** M<n>   **Config:** experiments/configs/<id>.yaml

### What changed since 0.(N-1)
...

### Measured performance
| Metric | v0.(N-1) | v0.N | Δ [95% CI] |

### Limitations identified in THIS version
| # | Limitation | Evidence | Severity | Addressed in |
|---|---|---|---|---|

### What we tried that did NOT work
...
```

---

## Version 0.1 — Standard AutoML

**Released:** 2026-11-26   **Owner:** M3 (R)
**Configs:** `experiments/configs/v0_1__<model>-<feature_set>__seed<42|43|44>__20261126.yaml` (18 runs)
**Reproduce:** `python scripts/run_automl.py --version v0_1 --trials 30`, then
`python scripts/analyse_version.py --version v0_1 --date 20261126` for every
diagnostic below. All numbers are on the 2015-H1 validation block
(120,790 loans, chance AP = 0.1512); the test block was not read.

Scope per the guidelines: data preparation, feature engineering, model selection
across standard algorithms, hyperparameter optimisation.

### Contents

| Stage | Implementation |
|---|---|
| Data preparation | Module 1's cohort and Module 2's out-of-time split, unchanged; the test block is dropped at load (`load_experiment_data`). Inside each fitted pipeline: median imputation with missingness indicators, standard scaling for the linear families only, one-hot encoding with unknown levels ignored |
| Feature engineering | Two feature sets: Module 1's six **approved** fields (headline) and the 21-field **extended** week-2 sensitivity set (not yet signed off by Module 1). `DropCorrelatedColumns` (\|r\| ≥ 0.999 and constants, decided per training fold) removes the duplicated FICO columns |
| Model selection | L2 logistic regression, CART decision tree, linear SVM with Platt calibration. Excluded with reasons in `src/models/classical.py`: linear regression (not a probability), kernel SVM (quadratic in 306k rows), L1 penalties (measured 30–49 s per fit for no AP gain), class weighting (distorts probabilities, no ranking gain) |
| Hyperparameter optimisation | Optuna TPE, 30 trials per family, objective = mean AP over the four rolling-origin folds of the training block, no pruning; winner refitted on the whole training block and scored once on validation; seeds 42, 43, 44 |

### Measured performance

Validation AP, 95 % paired-bootstrap interval on the difference (seed 42; the
three seeds agree to the fourth decimal for the linear models, see L1.5).

| Model | Feature set | AP | vs baseline | vs grade | vs int_rate | Wins (of 3 seeds) |
|---|---|---|---|---|---|---|
| Week-2 baseline (logreg, C = 1) | approved | 0.2095 | — | −0.0214 | −0.0422 | reference |
| logreg (tuned, C ≈ 0.06) | approved | 0.2096 | +0.0000 [−0.0001, +0.0001] | −0.0213 [−0.0251, −0.0176] | −0.0422 [−0.0469, −0.0378] | 0 / 0 / 0 |
| linear_svm | approved | 0.2086 | −0.0010 [−0.0015, −0.0004] | −0.0223 | −0.0432 | 0 / 0 / 0 |
| decision_tree | approved | 0.2064 (mean) | −0.0031 (mean) | −0.0245 | −0.0453 | 0 / 0 / 0 |
| **logreg (tuned, C ≈ 0.01)** | extended | **0.2512** | **+0.0416 [+0.0378, +0.0456]** | **+0.0203 [+0.0160, +0.0240]** | −0.0006 [−0.0055, +0.0039] | 3 / 3 / 0 |
| linear_svm | extended | 0.2506 | +0.0411 [+0.0372, +0.0451] | +0.0197 [+0.0154, +0.0235] | −0.0011 [−0.0061, +0.0032] | 3 / 3 / 0 |
| decision_tree | extended | 0.2304 (mean) | +0.0209 (mean) | −0.0005 (mean) | −0.0213 (mean) | 3 / 0 / 0 |

Secondary metrics of the best model per feature set (seed 42):

| Model | ROC-AUC | Brier (chance 0.1284) | ECE |
|---|---|---|---|
| logreg, approved | 0.6230 | 0.1257 | 0.0163 |
| logreg, extended | 0.6703 | 0.1227 | 0.0125 |
| linear_svm, extended | 0.6701 | 0.1254 | 0.0388 |

**Verdict.** On the approved features, v0.1 does not improve on the baseline:
the tuned logistic regression *is* the baseline, and the two other families are
measurably worse. On the extended features, a linear model beats the lender's
grade in 3 of 3 seeds and shows **no detectable difference** from the lender's
interest rate, without using either as an input.

### Limitations identified

| # | Limitation | Evidence | Severity | Addressed in |
|---|---|---|---|---|
| L1.1 | **The linear families are saturated: the search, not the budget, is exhausted.** More trials or a wider C range cannot help | 23–28 of the 30 trials end within 0.001 AP of the best for logreg and linear SVM, in every seed and feature set; logreg and SVM rank the validation loans almost identically (Spearman 0.995); on the approved set the tuned C ≈ 0.06 scores exactly the fixed C = 1 baseline (+0.0000) | High | v0.2: families that model interactions and thresholds |
| L1.2 | **A single tree is the only non-linear family, and it is too unstable to exploit non-linearity.** | It loses to the linear models on both sets (approved −0.0031 vs baseline, CI excludes zero in 3/3; extended 0.2304 vs 0.2512); its objective is sharp (only 4–12 trials within 0.001 of the best) and its CV-to-train gap is the largest (extended: CV 0.194, train 0.228, i.e. lift 1.72× on train vs 1.52× on validation). There is a hint of signal it captures: inside grades E and F it is the best model (AP 0.375 and 0.481 vs 0.358 and 0.474 for logreg), on 4,626 and 628 loans only — suggestive, not established | High | v0.2: averaging (random forest) and boosting reduce the variance of trees while keeping their non-linearity |
| L1.3 | **The model separates risk inside a grade better than the lender, but separates the grades less well.** That is why it ties `int_rate` overall while beating it everywhere locally | Inside every grade A–F, logreg-extended has a higher AP than `int_rate` (A 0.0945 vs 0.0742; C 0.2419 vs 0.2053; F 0.4735 vs 0.4362), yet overall they tie (−0.0006 [−0.0055, +0.0039]). Rank agreement with `int_rate` is only 0.63: the two scores carry different information. The lender uses fields our sets do not contain | High for the "beat the lender" claim | Partly v0.2 (interactions between the fields we have); the rest is a data limitation for Module 1 (sign-off of more origination fields). `int_rate` stays a reference, never a feature |
| L1.4 | **The approved feature set caps every model below the lender's grade.** It is a data limitation, not a model one, and no AutoML version can remove it on its own | All three families lose to `grade` by 0.021–0.025, CI excluding zero in 3/3 seeds; the extended set gains +0.0416 over the baseline with the same algorithm | High | Module 1 (field sign-off). v0.2 re-runs the approved set to test doc 07 §6's first claim: if a higher-capacity family also stays at 0.21, the cap is confirmed |
| L1.5 | **Three seeds test almost nothing for convex models.** The "2 of 3 seeds" rule then reduces to the bootstrap | Logreg and SVM validation AP are identical across seeds to 1e-5 (logreg-approved 0.209561–0.209562); only the tree moves (0.2061–0.2067). The seed changes only the TPE trial order, and a flat objective lands on the same optimum | Medium (protocol) | v0.2: random forest and boosting use the seed for bootstrap and subsampling, so seed variance becomes measurable |
| L1.6 | **Probabilities are slightly too low on validation**, because the default rate rose between training and validation | Mean predicted PD 0.140 against 0.151 observed; observed rate exceeds the prediction by 1–2 points in deciles 2–8; training prevalence 0.1325, validation 0.1512. The Platt-calibrated SVM is three times worse (ECE 0.039 vs 0.0125); its sigmoid is fitted on cross-validated training predictions, and the cause of the extra error is not yet diagnosed | Medium (ranking is unaffected; the probability is) | Module 4 (`src/evaluation/calibration.py`); a recalibration step must be fitted on a later block, never on validation itself if validation is used to report |
| L1.7 | **No failure slice, but no drift diagnostic beyond six months either** | AP is stable by issue month (logreg-extended 0.237–0.260 over 2015-01 to 2015-06), by verification status and by home ownership; the gap to `int_rate` is largest for MORTGAGE (0.2131 vs 0.2191) and source-verified loans (0.2469 vs 0.2529). Fold AP does not trend down with the vintage (0.215, 0.203, 0.221, 0.240) | Low | Week 4: the 2015-H2 test block is the first out-of-time check beyond six months |

### What we tried that did NOT work

- **Tuning on the approved features.** Thirty trials per family moved the
  logistic regression by +0.0000 AP over the fixed C = 1 baseline (L1.1).
- **L1 penalties** for logreg and the linear SVM, dropped after a measured
  30–49 s per fit and no AP gain in the smoke runs (`src/models/classical.py`).
- **A deeper single tree.** The search chose depths 11–20 with leaves of
  400–1,050 loans; no depth beat the linear models (L1.2). Depth 20 is the upper
  bound of the space but was chosen in one seed only, the other two chose 11 and
  17, so the bound is not what limits the tree.
- **The linear SVM as a second linear family.** It adds nothing a logistic
  regression does not already give (Spearman 0.995), costs 7–8 min per seed on
  the extended set because of the calibration wrapper, and calibrates worse.
  It is kept in v0.1 for the record and should not be an ensemble member (v0.3).

### Consequences for the next versions

- **v0.2** must bring capacity with low variance (random forest, gradient
  boosting), run on **both** feature sets with the same 30-trial budget, and
  answer two questions: does it lift the approved set above 0.21 (L1.4), and does
  it beat `int_rate` on the extended set (L1.3)?
- **v0.3** needs diverse members. Measured diversity: logreg vs tree 0.77,
  logreg vs SVM 0.995. The tree family, or its v0.2 successors, is the diverse
  partner; the SVM is not.

---

## Version 0.2 — Advanced algorithms

**Released:** *TODO* **Owner:** M3

Covers *Step 3.2 — "Implement advanced versions of the algorithms seen in class"*.

### Limitation of v0.1 that motivated this version
L1.1 (linear families saturated) and L1.2 (a single tree is too unstable to use
non-linearity), with L1.3 and L1.4 as the two questions v0.2 must answer and
L1.5 as the protocol gap it closes.

### What changed
*TODO*

### Measured performance
| Metric | v0.1 | v0.2 | Δ [95 % CI] |
|---|---|---|---|

### Limitations identified
| # | Limitation | Evidence | Severity | Addressed in |
|---|---|---|---|---|
| L2.1 | *TODO* | | | v0.3 |

---

## Version 0.3 — Ensemble

**Released:** *TODO* **Owner:** M3

Covers *Step 3.5 — "Combine several algorithms for ensemble learning decision
making"*.

### Limitation of v0.2 that motivated this version
*TODO*

### Ensemble design
| Field | Value |
|---|---|
| Base learners | *TODO* |
| Combination rule | *TODO — voting / averaging / stacking* |
| How meta-features are produced | *TODO* |
| Why the base learners are diverse | *TODO — an ensemble of near-identical models adds nothing* |

> ⚠️ If you stack, the meta-features must come from predictions the base learners
> did not train on. With a time axis, be careful: a cross-validation scheme that
> is not a partition of the data cannot be used by every stacking implementation.

### Measured performance
| Metric | v0.2 | v0.3 | Δ [95 % CI] |
|---|---|---|---|

### Limitations identified
| # | Limitation | Evidence | Severity | Addressed in |
|---|---|---|---|---|
| L3.1 | *TODO* | | | v0.4 |

---

## Version 0.4 — Out-of-course algorithm

**Released:** *TODO* **Owner:** M4

Covers *Step 3.6–3.8*. Algorithm description and paper justification:
`docs/11_ALGORITHM_CARD_DL.md`.

> ⚠️ **Step 3.5 (ensemble) and Step 3.6 (out-of-course algorithm) are two
> separate requirements.** One deliverable cannot satisfy both. If v0.3 is your
> ensemble, v0.4 must be something genuinely outside the course syllabus.

### Limitation of v0.3 that motivated this version
*TODO*

### Measured performance
| Metric | Baseline | v0.3 | v0.4 | Δ vs baseline [95 % CI] |
|---|---|---|---|---|

### Limitations identified
| # | Limitation | Evidence | Severity |
|---|---|---|---|
| L4.1 | *TODO* | | |

---

## Cross-version summary

| Version | Headline change | Primary metric | Δ vs baseline | Verdict |
|---|---|---|---|---|
| Baseline | logreg C = 1, approved features (week 2) | AP 0.2095 [0.2055, 0.2139] | — | reference |
| v0.1 | tuned logreg / tree / linear SVM, 30 TPE trials | approved 0.2096; extended 0.2512 | approved +0.0000 [−0.0001, +0.0001]; extended +0.0416 [+0.0378, +0.0456] | no gain on approved; extended beats grade (3/3), ties int_rate |
| v0.2 | | | | |
| v0.3 | | | | |
| v0.4 | | | | |

### If a version did not improve anything

*TODO — Say so. A version that fails to beat its predecessor is a legitimate
result when the comparison is fair and the reason is analysed. The rubric asks
you to "analyze and critique your results"; manufacturing an improvement by
under-tuning the previous version is the failure mode it is guarding against.*
