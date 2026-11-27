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
at commit `7d90609`. 17 of them record `git.dirty: true` by mistake: `_git_state`
counted the untracked configs written earlier in the same run. The code was
unchanged throughout; the flag is fixed from v0.2 on (`src/utils/io.py`).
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
| Model selection | L2 logistic regression, CART decision tree, linear SVM with Platt calibration. Excluded with reasons in `src/models/classical.py`: linear regression (not a probability), kernel SVM (quadratic in 306k rows), L1 penalties (measured 30–49 s per fit for no AP gain), class weighting (distorts probabilities; excluded by reasoning, its ranking effect was not measured) |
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
| L1.1 | **The linear families are saturated: the search, not the budget, is exhausted.** More trials or a wider C range cannot help | 23–28 of the 30 trials end within 0.001 AP of the best for logreg and linear SVM, in every seed and feature set; logreg and SVM rank the validation loans almost identically (Spearman 0.995); on the approved set the tuned C ≈ 0.06 scores exactly the fixed C = 1 baseline (+0.0000). An exhaustive grid confirms it (doc 07 §2.1, `scripts/run_grid_search.py`, seed 42, `grid__summary__20261127.csv`). Over 13 values of C, the grid's best is the grid point next to TPE's: 0.1 vs 0.059 (approved) and 0.01 vs 0.012 (extended). Fold AP is equal to 1e-5 (0.1863, 0.2199). Validation AP is equal too, grid − TPE +0.00001 with intervals inside ±0.00003. 25 of the 30 TPE trials lie within 0.001 of the grid's best. Data-driven feature selection does not help either (doc 07 §2.1, `scripts/run_feature_selection.py`, extended set, seed 42, `featsel__summary__20261127.csv`). Out of 44 encoded columns: an L1 selector at C = 0.1 drops 10 (fold AP 0.2199, the same as no selection; validation −0.00005 [−0.00013, +0.00004]); an ANOVA filter loses AP as k shrinks (0.2193 at 30 columns, 0.2031 at 5); RFE does worst (0.1765 at 10 columns), because it ranks standardised numeric columns and unscaled 0/1 indicators on one coefficient scale | High | v0.2: families that model interactions and thresholds |
| L1.2 | **A single tree is the only non-linear family, and it is too unstable to exploit non-linearity.** | It loses to the linear models on both sets (approved −0.0031 vs baseline, CI excludes zero in 3/3; extended 0.2304 vs 0.2512); its objective is sharp (only 4–12 trials within 0.001 of the best) and its CV-to-train gap is the largest (extended: CV 0.194, train 0.228, i.e. lift 1.72× on train vs 1.52× on validation). There is a hint of signal it captures: inside grades E and F it is the best model (AP 0.375 and 0.481 vs 0.358 and 0.474 for logreg), on 4,626 and 628 loans only — suggestive, not established. The grid-search check (doc 07 §2.1) shows the same flat optimum. Over 5 depths × 5 leaf sizes × 2 criteria, the grid picks a different tree from TPE with the same score: depth 8 / leaf 500 / entropy vs depth 20 / leaf 946 / gini on approved (fold AP 0.1813 vs 0.1815), and depth 12 / leaf 500 vs depth 18 / leaf 457 on extended (0.1938 vs 0.1937). On validation, grid − TPE is −0.00001 [−0.0010, +0.0011] and +0.0005 [−0.0005, +0.0014]. On extended, depths 12, 16 and 20 tie at leaf 500: the leaf size, not the depth, sets the score | High | v0.2: averaging (random forest) and boosting reduce the variance of trees while keeping their non-linearity |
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

**Released:** 2026-11-26   **Owner:** M3 (R)
**Configs:** `experiments/configs/v0_2__<model>-<feature_set>__seed<42|43|44>__20261126.yaml`
(12 runs, commit `fd7bc17`, clean tree)
**Reproduce:** `python scripts/run_automl.py --version v0_2 --trials 30`, then
`python scripts/analyse_version.py --version v0_2 --date 20261126`. Validation
block 2015-H1, chance AP = 0.1512; the test block was not read.

Covers *Step 3.2 — "Implement advanced versions of the algorithms seen in class"*.

### Limitation of v0.1 that motivated this version

L1.1 (linear families saturated) and L1.2 (a single tree is too unstable to use
non-linearity), with L1.3 and L1.4 as the two questions v0.2 must answer and
L1.5 as the protocol gap it closes.

### What changed

| Stage | v0.1 | v0.2 |
|---|---|---|
| Families | logreg, decision tree, linear SVM | **random forest** (bagging, 300 trees) and **LightGBM** (gradient boosting) |
| Search spaces | 1–3 knobs | capacity knobs only: RF `max_features`, `min_samples_leaf`, `max_samples`; LightGBM `learning_rate`, `n_estimators`, `num_leaves`, `min_child_samples`, `colsample_bytree` |
| Seeds | change only the TPE trial order | also drive the bootstrap (RF) and the 80 % row subsampling (LightGBM) |
| References | baseline, grade, int_rate | the same, **plus the v0.1 logreg** on the same feature set and seed |
| Unchanged | | blocks, folds, feature sets, preprocessing, 30 TPE trials × 4 folds, bootstrap, decision rule (doc 07 §2.2) |

Families not kept, from a timing screen on the extended training block:
XGBoost (5.7 s per fit) and sklearn's HistGradientBoosting (7.5 s) are the same
boosting mechanism as LightGBM (1.8 s). **Disclosure:** that screen also printed
the validation AP of the four candidates at default settings. No hyperparameter
was taken from it, but it may have influenced the choice of families. It is
logged in `ai_governance/PROMPT_LOG.md`.

### Measured performance

Validation AP; Δ is the 95 % paired-bootstrap interval of the difference (seed
42), "wins" counts the seeds whose interval lies above zero.

| Model | Features | AP (mean of 3 seeds) | vs v0.1 logreg | vs grade | vs int_rate |
|---|---|---|---|---|---|
| random_forest | approved | 0.2093 | −0.0001 [−0.0022, +0.0019], 0/3 | −0.0215, 0/3 | −0.0423, 0/3 |
| lightgbm | approved | 0.2103 | +0.0009 [−0.0007, +0.0024], 0/3 | −0.0205, 0/3 | −0.0413, 0/3 |
| random_forest | extended | 0.2566 | +0.0060 [+0.0036, +0.0083], 3/3 | +0.0263, 3/3 | +0.0054 [+0.0006, +0.0104], **1/3** |
| **lightgbm** | extended | **0.2629** | **+0.0116 [+0.0095, +0.0137], 3/3** | **+0.0318 [+0.0274, +0.0361], 3/3** | **+0.0110 [+0.0060, +0.0157], 3/3** |

Secondary metrics (seed 42):

| Model | Features | ROC-AUC | Brier (chance 0.1284) | ECE |
|---|---|---|---|---|
| v0.1 logreg | extended | 0.6703 | 0.1227 | 0.0125 |
| random_forest | extended | 0.6771 | 0.1223 | 0.0153 |
| lightgbm | extended | 0.6814 | 0.1217 | 0.0112 |

**Verdict.**
- **Approved features: no change.** Neither ensemble of trees beats the v0.1
  logistic regression. This was the test of doc 07 §6's first claim, "the
  feature set, not the algorithm, limits performance", and the claim stands.
- **Extended features: LightGBM is the first model to beat the lender's
  interest rate**, in 3 of 3 seeds, and it beats v0.1 in 3 of 3. The random
  forest beats v0.1, but against `int_rate` only in 1 of 3 seeds, which the
  decision rule does not count as a win.

### Limitations identified

| # | Limitation | Evidence | Severity | Addressed in |
|---|---|---|---|---|
| L2.1 | **Capacity does not lift the approved feature set.** The headline result is capped by the data; no later AutoML version can move it | LightGBM +0.0009 and RF −0.0001 vs v0.1, 0/3 seeds each; every approved model still loses to `grade` by about 0.021 in 3/3 seeds. Confirms L1.4 | High | Module 1: sign-off of more origination fields. v0.3 and v0.4 keep reporting the approved set so that the cap stays visible |
| L2.2 | **The random forest overfits and its search hits a bound** | Train AP 0.39 (lift 2.97× chance) against validation 0.257 (1.70×); `min_samples_leaf` chosen at 21 and 21, against a lower bound of 20, in 2 of 3 seeds on the extended set. It is also the most expensive family: 1,319–1,697 s per seed on the extended set, against 363–551 s for LightGBM | Medium | Not widened: the bound is what keeps the forest from memorising the 2012–2014 vintages, and it already overfits. Its role in v0.3 is decided by the stacking weights, not assumed |
| L2.3 | **The search budget is not exhausted on the extended set.** LightGBM's score is a lower bound of what the family can do | Best trial at 24–29 of 30 in 4 of the 6 extended runs; only 3–15 trials within 0.001 AP of the best (23–28 for the v0.1 linear models) | Medium | Not addressed by raising the budget for one family, which would break the equal-budget rule (doc 07 §2.1). Reported as is |
| L2.4 | **The strong models are near copies of each other**, which limits what combining them can add | Rank agreement on validation: LightGBM vs RF 0.965, LightGBM vs v0.1 logreg 0.938, RF vs logreg 0.912. The only distinct member, the v0.1 tree (0.81 vs LightGBM), is also the weakest | High for v0.3 | v0.3 measures it: an average and a stacked combination, against LightGBM alone |
| L2.5 | **Probabilities remain too low on validation**; more capacity did not fix it | LightGBM mean predicted PD 0.140 against 0.151 observed; observed exceeds predicted by 1–2 points in deciles 3–9, while the lowest decile is over-predicted (0.040 vs 0.035). Same pattern and cause as L1.6: the default rate rose from 0.1325 (train) to 0.1512 (validation) | Medium (ranking unaffected) | Module 4 calibration (`src/evaluation/calibration.py`), fitted on a later block than training |
| L2.6 | **The gain over `int_rate` is measured on the block that chose the model** | LightGBM was chosen as the v0.2 winner on validation, and the timing screen showed validation scores before tuning (disclosure above). Lift by month stays above `int_rate` in all six months of 2015-H1 (e.g. 2015-04: 0.2742 vs 0.2536) | High for the claim | Week 4: the 2015-H2 test block is scored once, for the final model only (doc 07 §2.4) |

What L1.3 became: LightGBM now beats `int_rate` inside every grade A–G
(A 0.0982 vs 0.0742; D 0.3237 vs 0.2784) **and** overall. It also closes the
two slices where v0.1 trailed the rate: home ownership MORTGAGE (0.2242 vs
0.2191) and source-verified income (0.2580 vs 0.2529). Its rank agreement with
`int_rate` is still only 0.655: the two scores keep carrying different
information, but `int_rate` stays a reference, never a feature or an ensemble
member.

### What we tried that did NOT work

- **More capacity on the approved features** (L2.1): two families, 30 trials
  each, no detectable gain.
- **The random forest as the headline non-linear model**: better than v0.1, but
  not better than `int_rate` by the decision rule, and three times slower than
  LightGBM (L2.2).

---

## Version 0.3 — Ensemble

**Released:** 2026-11-26   **Owner:** M3 (R)
**Configs:** `experiments/configs/v0_3__<average|stacking>-<feature_set>__seed<42|43|44>__20261126.yaml`
(12 runs, commit `98cdc5e`, clean tree)
**Reproduce:** `python scripts/run_automl.py --version v0_3 --trials 30` (needs
the recorded v0.1 and v0.2 runs; `--trials` is ignored, v0.3 runs no search),
then `python scripts/analyse_version.py --version v0_3 --date 20261126`.
Stacking weights and diversity are in each result file, under `best_params`
and `extra.diversity`. Validation block 2015-H1, chance AP = 0.1512; the test
block was not read.

Covers *Step 3.5 — "Combine several algorithms for ensemble learning decision
making"*.

### Limitation of v0.2 that motivated this version

L2.4: the strong models are near copies of each other (rank agreement
0.91–0.965), so whether combining them helps is an open question that only a
measured ensemble answers. L2.2 decides nothing in advance: the random forest
enters as a member and the stacking weights show whether it earns its place.

### Ensemble design

| Field | Value |
|---|---|
| Base learners | v0.1 logistic regression, v0.2 random forest, v0.2 LightGBM, each with the hyperparameters its own 30-trial search chose for this seed and feature set. **No new search**: the only parameters v0.3 learns are the stacking weights, so the equal-budget rule (doc 07 §2.1) is not broken in its favour |
| Combination rules | **average** of the member probabilities (nothing learned, the control) and **stacking**: a logistic regression on the member logits, C = 1 |
| How meta-features are produced | Out-of-fold predictions on the four **disjoint** rolling-origin windows (2013-H1, 2013-H2, 2014-H1, 2014-H2; 263k loans). Each row is predicted by a member fitted on earlier months only. sklearn's `StackingClassifier` is not used: it needs a partition of the rows, and the folds are not one (2012 is never a window). The stacker is then fitted on all four windows and applied to the members' recorded validation predictions |
| Fold score of a combination | Forward-chained: window k is scored by a combiner fitted on the windows before k. Stacking is therefore scored on three windows, the average on four (see L3.3) |
| Why the base learners might be diverse | Three mechanisms (a linear model, bagging, boosting). The measured answer is that they are not: see L3.1 |

### Measured performance

Validation AP, mean of 3 seeds; Δ is the 95 % paired-bootstrap interval (seed
42); "wins" counts the seeds whose interval lies above zero, "loses" those
below.

| Model | Features | AP | vs v0.2 LightGBM | vs baseline | vs grade | vs int_rate |
|---|---|---|---|---|---|---|
| average | approved | 0.2109 | +0.0005 [−0.0001, +0.0012], wins 1/3 | +0.0014 [+0.0004, +0.0024], **wins 3/3** | −0.0200, 0/3 | −0.0408, 0/3 |
| stacking | approved | 0.2106 | +0.0002 [−0.0002, +0.0006], wins 1/3 | +0.0011 [−0.0003, +0.0024], 0/3 | −0.0203, 0/3 | −0.0411, 0/3 |
| average | extended | 0.2598 | −0.0028 [−0.0040, −0.0017], **loses 3/3** | +0.0504, 3/3 | +0.0290, 3/3 | +0.0082, 3/3 |
| stacking | extended | 0.2617 | −0.0014 [−0.0022, −0.0007], **loses 3/3** | +0.0518, 3/3 | +0.0304, 3/3 | +0.0096, 3/3 |
| *v0.2 LightGBM (reference)* | extended | *0.2629* | — | *+0.0532* | *+0.0318* | *+0.0110* |

Stacking weights on the member logits (logreg, random forest, LightGBM), by seed:

| Features | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| approved | 0.19, 0.48, 0.56 | 0.23, 0.59, 0.54 | 0.16, 0.27, 0.74 |
| extended | 0.22, 0.34, 0.56 | 0.17, 0.31, 0.65 | 0.16, 0.15, 0.75 |

ECE on validation, extended set, seed 42: stacking 0.0094, average 0.0141,
v0.2 LightGBM 0.0112.

**Verdict.**
- **Extended features: v0.3 does not improve on v0.2.** Both combinations are
  measurably worse than LightGBM alone in 3 of 3 seeds. Stacking loses less
  than averaging, so learning the weights helps, but not enough. The best
  model remains v0.2 LightGBM.
- **Approved features: the average is the first model to beat the week-2
  baseline by the decision rule** (3/3 seeds), but the gain is +0.0014 AP and
  it does not beat v0.2 (1/3). It is a statistically detectable,
  practically negligible change, and it does not lift the cap of L2.1.

### Limitations identified

| # | Limitation | Evidence | Severity | Addressed in |
|---|---|---|---|---|
| L3.1 | **The members make the same errors**, so there is almost nothing for a combination to cancel | Correlation of the errors y − p on the out-of-fold rows: 0.995–0.997 on the extended set, 0.998–0.9996 on the approved set (seed 42). **These figures must be read against a floor, not against zero** (raised by Module 4, L4.6): with 15 % defaults the residual is dominated by y, so two *independent* score vectors already give a residual correlation of 0.956–0.962 on the extended set and 0.983–0.986 on the approved set (validation, seed 42, member scores shuffled; analytically ≈ var(y)/(var(y)+var(p))). Measured above that floor, the agreement is still high: on validation the observed residual correlations (0.9953–0.9978 extended, 0.9986–0.9998 approved) cover 88–94 % and 92–99 % of the distance from the floor to 1. The floor-free measure says the same: the members share 71–80 % of their riskiest decile (12,079 loans) on the extended set and 69–86 % on the approved set, against 10 % by chance. Where two members disagree, the loans only LightGBM flags default more often (28.5–29.3 %) than those only logreg or RF flag (24.3–25.1 %), so the others add worse picks, not different good ones. On validation the stacked score agrees with v0.1 logreg at rank correlation 0.96 and with the average at 0.999 | High | v0.4 (Module 4): a member that errs elsewhere is the only way an ensemble can help. The diversity measure is `src/models/ensemble.py::diversity_report`, to apply to v0.4 before combining, read against its shuffled floor or with the top-decile overlap |
| L3.2 | **The stacker is fitted where the members look alike, and applied where they do not.** It under-weights LightGBM | On the out-of-fold windows, where each member has seen 12–30 months, the members are close: AP 0.2279 (LightGBM), 0.2248 (RF), 0.2236 (logreg), seed 42. Refitted on all 36 training months, they separate on validation: 0.2629, 0.2566, 0.2512 (means). The tree ensembles gain more from data than the linear model, so the weights learned on the windows give LightGBM only 0.56–0.75 | High | Not fixed in v0.3. A remedy is to fit the stacker on a block predicted by members trained on as much history as the final ones, e.g. a holdout after the training block, which here would be validation itself and is excluded |
| L3.3 | **Fold scores of the combinations are not comparable with those of single models** | Stacking skips the first window (2013-H1), which scores below the mean of the three later ones (LightGBM, seed 42: 0.2152 against 0.2264; the lowest window is 2013-H2 for every model and seed), so its CV mean over three windows is raised by the omission alone. On the same three windows, seed 42, stacking scores 0.2278 against 0.2264 for LightGBM, a gain that **validation contradicts** (−0.0014) | Medium (reporting) | Compare fold scores on matched windows only; the report quotes validation for every version |
| L3.4 | **Calibration improves, ranking does not** | Stacking ECE 0.0094 against 0.0112 for LightGBM; mean predicted PD 0.142 against 0.151 observed: the under-prediction of L1.6 and L2.5 remains, smaller | Low | Module 4 calibration, for whichever model is final |
| L3.5 | **No slice where the ensemble wins** | Stacking stays below v0.2 LightGBM in each of the six months of 2015-H1 (e.g. 2015-04: 0.2720 vs 0.2742) and in every grade except A (0.0985 vs 0.0982); its gap to `int_rate` is positive in every grade and month | Low | — |

### What we tried that did NOT work

- **Averaging** three tuned members: −0.0031 AP against the best member on the
  extended set (L3.1).
- **Stacking** on out-of-fold predictions: −0.0012 AP against the best member
  (L3.2), despite a fold score that suggested a gain (L3.3).
- Not tried, on purpose: re-tuning the members inside the ensemble, or tuning
  the stacker on validation. The first would give v0.3 a budget the others did
  not have; the second would leave no clean block to report on.

---

## Version 0.4 — Out-of-course algorithm

**Released:** 2026-11-27   **Owner:** M4 (A)
**Configs:** `experiments/configs/v0_4__ft_transformer-extended__seed<42|43|44>__20261127.yaml`
and `v0_4__ft_transformer-approved__seed42__20261127.yaml` (4 runs, clean tree
on all four).

**On the four runs recording three different commits** (`1a9fb0e` for extended
seeds 42–43, `68f3007` for seed 44, `cb214a6` for approved): the tree was clean
each time, and the modelling code is byte-identical across all of them —
`git diff 1a9fb0e cb214a6 -- src/` is empty. The intervening commits touch
documentation, governance, `.gitignore` and recorded results only. The runs are
comparable; the commit field moved because the write-up was committed between
refits, which is a workflow habit worth avoiding rather than a defect in the
numbers.

**Reproduce:** `python scripts/run_automl.py --version v0_4 --trials 30
--seeds 42 43 44 --feature-sets extended --date 20261127`, then the same with
`--seeds 42 --feature-sets approved`. Needs the recorded v0.1–v0.3 runs for the
reference comparisons. Expect roughly 50 min for the search and 8–25 min per
refit on 4 CPU threads. All validation numbers below are on the 2015-H1 block
(120,790 loans, chance AP 0.1512); test-block figures are marked as such and
come from the single scoring in `experiments/results/final_test__20261127.json`.

Covers *Step 3.6–3.8*. Algorithm description and paper justification:
`docs/11_ALGORITHM_CARD_DL.md`.

> ⚠️ **Step 3.5 (ensemble) and Step 3.6 (out-of-course algorithm) are two
> separate requirements.** One deliverable cannot satisfy both. If v0.3 is your
> ensemble, v0.4 must be something genuinely outside the course syllabus.

### Limitation of v0.3 that motivated this version

**L3.1** — the members make the same errors (out-of-fold error correlation
0.995–0.9996), so the ensemble had nothing to cancel and landed below the
single LightGBM it combined. L3.1's own recommendation names the remedy: "a
member that errs elsewhere is the only way an ensemble can help". A fourth tree
would not be that member.

**FT-Transformer** (Gorishniy et al., NeurIPS 2021) is the different mechanism:
attention over feature tokens rather than axis-aligned splits. Whether it
actually errs elsewhere is not assumed — it is measured with the same
`diversity_report` that produced L3.1, and reported in §Limitations below
whichever way it comes out.

### Measured performance

Validation block (2015-H1, 120,790 loans, chance AP 0.1512). Extended features.
Primary metric averaged over seeds 42/43/44; secondary metrics at seed 42, since
they are not averaged. **The test block was not read.**

| Metric | Baseline (approved) | v0.3 stacking | **v0.4 FT-Transformer** | Δ v0.4 vs baseline [95 % CI] |
|---|---|---|---|---|
| Average precision (mean of 3 seeds) | 0.2095 | 0.2617 | **0.2512** | **+0.0417**, 3/3 seeds, every interval excluding zero (seed 42: +0.0432 [+0.0391, +0.0472]) |
| Seed spread (max − min) | — (1 seed) | 0.0009 | **0.0027** | 3× v0.3's, and 170× v0.1's 1.6 × 10⁻⁵ |
| ROC-AUC | 0.6230 | 0.6809 | 0.6719 | +0.0489 |
| Brier | 0.1257 | 0.1217 | 0.1234 | −0.0023 (lower is better) |
| ECE | 0.0165 | **0.0094** | 0.0309 | +0.0144 — v0.4 is the **worst**-calibrated version |
| Fit time (seed 42) | 2 s | 44 s | 835 s | 417× the baseline |

**Against the version it had to beat:** v0.4 − v0.2 LightGBM = **−0.0117**
(−0.0100, −0.0117, −0.0133 per seed), **0 of 3 seeds won, every interval
excluding zero**. Against `int_rate` the difference changes sign across seeds
(+0.0010, −0.0009, −0.0017), which is no detectable effect; against `grade` it
wins 3/3 by +0.0203. Full table and the reading: `docs/11` §6.

**v0.4 does not improve on v0.3, and does not improve on v0.1 either.** It is
reported as a negative result at equal trial count. Per Step 3.8 that is a valid
outcome; the expectation was pre-registered in `docs/11` §4.3 before the run, and
it was correct.

### Limitations identified

The first three are properties of the budget, fixed before any result was seen,
and all three point the same way: **they can only depress v0.4's measured
performance, never inflate it.** That direction is what lets the comparison
survive them.

| # | Limitation | Evidence | Severity | Where it is handled |
|---|---|---|---|---|
| L4.1 | **A v0.4 trial is not a v0.1 trial.** The trial *count* is identical, 30, but the cost of each one was cut three ways to fit the hardware: a 40,000-row subsample of the training window, at most 4 epochs against 15 for the refit, and one forward-chained window instead of four | One full fit is about 240 s per epoch on 306,462 rows with 4 CPU threads, against 1.8 s for a whole LightGBM fit. 30 × 4 folds × 10 epochs is several days | High (protocol) | Declared in `src/automl/v0_4.py` and `docs/11` §3.4. `tests/test_v0_4.py::test_the_search_is_cheaper_than_the_refit` fails if the budget is ever inverted |
| L4.2 | **The search is shared across seeds.** It runs once per feature set under seed 42; seeds 43 and 44 reuse its configuration and vary only initialisation, batch order and the refit. v0.1–v0.3 re-search per seed | `src/automl/v0_4.py::run`, the `seed == SEEDS[0]` branch | Medium | v0.4's seed-to-seed spread is therefore an **underestimate** of what a full re-search would give, and must not be read as evidence that this model is more stable than the others |
| L4.3 | **Capacity is capped below the paper's default.** `d_token` 64 against 192, 1–2 blocks against 3, 4 heads against 8, 15 epochs against train-to-convergence under patience 16 | `docs/11` §3.4 compares every searched range with Table 12 of the paper | Medium | A negative result for v0.4 cannot be reported as "FT-Transformer does not work here" — only as "this budget of FT-Transformer does not" |
| L4.4 | **Fold scores cover one window, not four.** `cv_mean` is the best trial's score on the most recent forward-chained window, recorded with `n_folds = 1` rather than padded to look comparable | `src/automl/v0_4.py`, the `results` dict | Low (reporting) | Consistent with L3.3: fold scores were already not comparable across versions, and the report quotes validation for every version |
| L4.5 | **The architecture was drafted from recollection and departed from its own citation** in three places | `AI_AUDIT.md` A-4: GELU for ReGLU, uniform pre-norm for the paper's first-layer removal, and weight decay on parameters Table 12 exempts. Measured effect 0.2501 → 0.2486, i.e. noise | Major (caught) | Corrected; three regression tests in `tests/test_deep.py` pin the fidelity |
| L4.6 | **Residual correlation has a floor of ~0.96 on this target, so the figures quoted in L3.1 overstate agreement.** Shuffling two prediction vectors so they are genuinely independent still gives a residual correlation of 0.957–0.962, because on a 15 %-prevalence target the residual `y − p` is dominated by `y`. Reading 0.9972, or L3.1's 0.995–0.9996, against a floor of zero suggests near-total agreement where the real excess over independence is much smaller | Measured in `docs/11` §6.1: shuffled pairs 0.9623 / 0.9620 / 0.9571 against observed 0.9972 / 0.9971 / 0.9966 | Medium (reporting) | **Raised for Module 3, not edited into their document.** L3.1's *conclusion* survives — the pairwise ordering is unaffected because every pair carries the same artefact — but the number needs its floor to be interpretable. Module 4 reports top-decile overlap (75.1 % against a 10 % chance level) and the disagreement default rates alongside it, which do not have this defect |
| L4.7 | **v0.4 does not deliver the diversity it was selected for — the premise of this version is refuted.** It was chosen as the "member that errs elsewhere" L3.1 asked for. It shares 75.1 % of its riskiest decile with LightGBM against a 10 % chance level, and overlaps the *linear* model more (79.0 %) than the tree it was meant to differ from. Where the two disagree, the loans v0.4 adds default at 23.9 % against 30.1 % for LightGBM's: it errs *worse*, not elsewhere | `docs/11` §6.1. Confirmed by blending: rank-averages score 0.2592 / 0.2610 / 0.2616 at weights 0.5 / 0.3 / 0.2 against LightGBM's 0.2627 — monotone towards LightGBM, so no weight contributes | High (result) | Reported as the finding rather than tuned away. It is bounded by L4.1–L4.3: a *larger* budget of this architecture might err elsewhere, and that is the one open question this module leaves. The constructive reading is in `docs/11` §6.1 — three families within 0.012 AP flagging the same loans puts the ceiling in the signal, not the capacity |
| L4.8 | **On the approved feature set the architecture is inert, and it was run under one seed rather than three.** v0.4 scores 0.2096 against the baseline's 0.2095 (+0.0001 [−0.0013, +0.0014]) and v0.1 logreg's 0.2096, loses to `grade` by 0.0213 and to `int_rate` by 0.0421, and its early stopping fires at **epoch 0** — the holdout score peaks after the first pass and never improves. Five fields, three of them the same FICO number, give attention nothing to attend to | `v0_4__ft_transformer-approved__seed42__20261127.json`. Every version on this set lies in 0.2095–0.2109, a spread of 0.0014, against `grade` 0.2309 and `int_rate` 0.2517 | Medium (one seed, by budget) | The single seed is a declared budget cut, not an oversight: the extended set carries the headline and three seeds, and a second and third seed here would refine a number already shown to be indistinguishable from a logistic regression. It is the cleanest statement of L1.4/L2.1 the project has: **capacity cannot substitute for fields** |

---

## Cross-version summary

| Version | Headline change | Primary metric | Δ vs baseline | Verdict |
|---|---|---|---|---|
| Baseline | logreg C = 1, approved features (week 2) | AP 0.2095 [0.2055, 0.2139] | — | reference |
| v0.1 | tuned logreg / tree / linear SVM, 30 TPE trials | approved 0.2096; extended 0.2512 | approved +0.0000 [−0.0001, +0.0001]; extended +0.0416 [+0.0378, +0.0456] | no gain on approved; extended beats grade (3/3), ties int_rate |
| v0.2 | random forest and LightGBM, same budget | approved 0.2103; extended 0.2629 (LightGBM) | approved +0.0007 (0/3 vs v0.1); extended +0.0533 [+0.0492, +0.0574] | no gain on approved; extended LightGBM beats v0.1, grade and int_rate (3/3 each) |
| v0.3 | average and temporal stacking of logreg, RF, LightGBM; no search | approved 0.2109 (average); extended 0.2617 (stacking) | approved +0.0014 [+0.0004, +0.0024] (3/3); extended +0.0518 [+0.0479, +0.0559] | no improvement on v0.2: extended stacking loses to LightGBM 3/3; approved average beats the baseline 3/3 by a negligible +0.0014 |
| v0.4 | FT-Transformer (Gorishniy et al., NeurIPS 2021) from scratch, 30 trials at reduced per-trial cost | extended 0.2512 (mean of 3 seeds, range 0.2500–0.2527); approved 0.2096 (seed 42, L4.8) | extended +0.0417 [+0.0391, +0.0472] (3/3); approved +0.0001 [−0.0013, +0.0014] | **no improvement, as pre-registered**: loses to v0.2 LightGBM −0.0117 (0/3, every interval excluding zero), indistinguishable from v0.1 logreg (+0.0015 [−0.0004, +0.0034]) and from `int_rate` (sign changes across seeds); beats `grade` 3/3. The diversity premise that motivated it is **refuted** (L4.7), and it is the worst-calibrated version (ECE 0.0309) and 170× more seed-sensitive than v0.1 |

### If a version did not improve anything

**v0.3 did not improve on v0.2**, and we report it as such. The comparison is
fair: the members are the v0.1 and v0.2 models with their own tuned
hyperparameters, v0.3 received no extra search, and LightGBM v0.2 is compared
on exactly the predictions it reported. The reason is measured, not guessed:
the members make the same errors (L3.1: 71–80 % of their riskiest decile in
common against 10 % by chance; error correlation ≥ 0.995 against an
independence floor of about 0.96) and the
stacker is fitted on windows where they look more alike than they do once
trained on the full history (L3.2). The fold scores even suggested a small
gain that validation contradicts (L3.3), a reminder of why the decision rule
reads validation, and why the test block is kept until every selection is
frozen (it was scored once, in week 4; doc 07 change log, 2026-11-27).

On the approved features, the average beats the week-2 baseline in 3 of 3
seeds, but by +0.0014 AP: a detectable difference, not a useful one. The
feature-set cap of L1.4 and L2.1 stands.
