# CHANGELOG — AutoML Pipeline Versions

The guidelines version the pipeline deliberately (*"Version 0.2, 0.3, 0.4,…"*).
This file is the public summary; the detailed analysis of what each version
fixed, and what it did not, lives in `docs/10_LIMITATIONS_LOG.md`.

**Rule: no new version without a documented limitation of the previous one.**

---

## [Unreleased] — scaffolding

- Repository structure, documentation templates, notebook outlines
- Baseline (logistic regression + calibration) implemented in `src/models/baseline.py` and fitted on the corrected split by `scripts/run_baseline.py` (seed 42): validation average precision 0.2095 [0.2055, 0.2139] against a 0.1512 chance level, ROC-AUC 0.6230, Brier 0.1257, ECE 0.0166. It loses to Lending Club's own grade (0.2309) by -0.0214 [-0.0253, -0.0176]. Card: `docs/05_BASELINE_CARD.md`. The test block has not been scored
- Grid-search check of the v0.1 baselines (2026-11-27): `src/automl/grid.py` and `scripts/run_grid_search.py` run an exhaustive `GridSearchCV` (logreg: 13 values of C; tree: 5 × 5 × 2) over the same folds, pipeline and score as the TPE search, and compare each grid winner with the recorded TPE winner. It is a check, not a version: no winner changes. Rationale in doc 07 §2.1. Result: the grid lands where TPE landed. Logreg's best C is the grid point next to TPE's, with equal fold and validation AP. The tree picks a different configuration with the same score (validation grid − TPE −0.00001 and +0.0005, intervals containing zero). Details in doc 10 L1.1–L1.2
- Feature-selection check (2026-11-27): `src/automl/feature_selection.py` and `scripts/run_feature_selection.py` compare the v0.1 logistic regression on the extended set with an ANOVA filter, RFE and an L1 selector, each inside the pipeline. No method beats keeping all 44 columns: the best (L1, C = 0.1) ties on folds (0.2199) and on validation (−0.00005 [−0.00013, +0.00004]); RFE does worst (0.1765 at 10 columns). A check, not a version

---

## [v0.3] — 2026-11-26 — Ensemble

**Motivated by:** L2.4 (the strong v0.2 models are near copies of each other)
**Owner:** M3 (R)   **Config:** `experiments/configs/v0_3__*__20261126.yaml` (12 runs, commit `98cdc5e`)

### Added
- `src/models/ensemble.py`: out-of-fold predictions on the four disjoint rolling-origin windows, average and stacking combiners, forward-chained fold scores, `diversity_report`
- `src/automl/v0_3.py`: logreg (v0.1), random forest and LightGBM (v0.2) with their recorded hyperparameters; no new search
### Results
| Feature set | v0.2 LightGBM | v0.3 best | Δ [95 % CI], seed 42 |
|---|---|---|---|
| extended | 0.2629 | 0.2617 (stacking) | −0.0014 [−0.0022, −0.0007], loses 3/3 |
| approved | 0.2103 | 0.2109 (average) | +0.0005 [−0.0001, +0.0012], wins 1/3 |
### Known limitations
- L3.1 the members make the same errors (error correlation ≥ 0.995 against an independence floor of ≈ 0.96; 71–80 % of the riskiest decile shared, 10 % by chance) → v0.4
- L3.2 the stacker is fitted on windows where the members look alike; L3.3 combination fold scores are not comparable with single models

## [v0.2] — 2026-11-26 — Advanced algorithms

**Motivated by:** L1.1 (linear families saturated), L1.2 (a single tree is too unstable)
**Owner:** M3 (R)   **Config:** `experiments/configs/v0_2__*__20261126.yaml` (12 runs, commit `fd7bc17`)

### Added
- Random forest and LightGBM families in `src/models/classical.py`; `src/automl/v0_2.py`, with the v0.1 logreg as a reference
### Changed
- `_git_state` ignores untracked files, which had flagged 17 of the 18 v0.1 configs as dirty
### Results
| Feature set | v0.1 logreg | v0.2 LightGBM | Δ [95 % CI], seed 42 |
|---|---|---|---|
| extended | 0.2512 | 0.2629 | +0.0116 [+0.0095, +0.0137], wins 3/3; beats `int_rate` 3/3 |
| approved | 0.2096 | 0.2103 | +0.0009 [−0.0007, +0.0024], wins 0/3 |
### Known limitations
- L2.1 capacity does not lift the approved features; L2.4 the strong models are near copies → v0.3
- L2.6 the gain over `int_rate` must be confirmed on the test block in week 4

## [v0.1] — 2026-11-26 — Standard AutoML

**Motivated by:** the week-2 baseline (first version)
**Owner:** M3 (R)   **Config:** `experiments/configs/v0_1__*__20261126.yaml` (18 runs, commit `7d90609`)

### Added
- `src/automl/pipeline.py` (Optuna TPE, 30 trials × 4 rolling-origin folds), `src/models/classical.py` (logreg, decision tree, linear SVM), `src/automl/experiment.py`, `src/automl/v0_1.py`, `scripts/run_automl.py`, `scripts/analyse_version.py`
### Results
| Feature set | Baseline | v0.1 logreg | Δ [95 % CI], seed 42 |
|---|---|---|---|
| approved | 0.2095 | 0.2096 | +0.0000 [−0.0001, +0.0001] |
| extended (sensitivity) | 0.2095 | 0.2512 | +0.0416 [+0.0378, +0.0456]; beats `grade` 3/3, ties `int_rate` |
### Known limitations
- L1.1 linear families saturated; L1.2 the single tree is too unstable → v0.2
- L1.4 the approved feature set caps every model below `grade` (data limitation, Module 1)

---

## Template for each release

```markdown
## [v0.N] — YYYY-MM-DD — <name>

**Motivated by:** L(N-1).x from docs/10_LIMITATIONS_LOG.md
**Owner:** M<n>   **Config:** experiments/configs/<run_id>.yaml

### Added
### Changed
### Results
| Metric | v0.(N-1) | v0.N | Δ [95 % CI] |
### Known limitations
- LN.1 … → addressed in v0.(N+1)
```

---

## Planned

| Version | Name | Guideline step | Owner | Status |
|---|---|---|---|---|
| v0.1 | Standard AutoML | Step 2.5 | M3 | ☑ released 2026-11-26 |
| v0.2 | Advanced algorithms | Step 3.2 | M3 | ☑ released 2026-11-26 |
| v0.3 | Ensemble | Step 3.5 | M3 | ☑ released 2026-11-26 |
| v0.4 | Out-of-course algorithm | Step 3.6–3.8 | M4 | ☐ |

> Step 3.5 (ensemble) and Step 3.6 (out-of-course algorithm) are **two separate
> requirements**. One deliverable cannot satisfy both.
