# PROMPT_LOG — Constrained AI Interactions

**Group 1 · ML-2026, ESILV**
Criterion 1 — **4 points**. Required: **4–6 entries, minimum 1 per student.**

---

## What full credit looks like

> *"Prompts specify data schema, leakage boundaries, statistical assumptions,
> and fallback tests; clear iteration from bare to constrained prompts."*

What scores zero:

> *"Relies on vague one-shot prompts ('Build a model for this CSV'); missing log
> or fewer than 4 entries."*

**Why constraint is the graded skill.** Ruta et al. (2025) measured the same
model going from **32.5 % to 92.5 %** accuracy once the analyst named the target
statistical test, listed the assumptions to verify, and specified a fallback.
Unconstrained models skip foundational checks and introduce silent leakage. So
each entry below must show the **iteration**: the bare prompt you started from,
what was wrong with the output, and the constrained prompt that replaced it.

The four slide-21 moves to apply in every prompt:
1. **load + inspect** — show first rows, dtypes, missingness
2. **check missingness** — which columns? related to other variables?
3. **fit a model** — name the model, name the features
4. **check your work** — what assumptions? what could go wrong?

---

## Required topic coverage

The brief names the high-stakes decisions to document. Cover all three:

| Topic | Entry | Author |
|---|---|---|
| Feature engineering & data leakage prevention | ☒ P-1 (+ P-5) | **O** (module 1) |
| Statistical test selection and assumption checking (normality, collinearity, class imbalance) | ☐ P-2 | **C** (module 2) |
| Model selection, hyperparameter tuning, and metric choice | ☐ P-3 | **R** (module 3) |
| Out-of-course algorithm & comparison protocol | ☐ P-4 | **A** (module 4) |

---

## Entry template

Copy this block for each entry. Store the raw transcript in
`ai_governance/prompts/P-N_<slug>.md` and link it.

```markdown
### P-N — <short title>

- **Author:** <name>  ·  **Date:** YYYY-MM-DD  ·  **Tool:** <name + version>
- **Module:** <1-4>
- **Decision at stake:** <feature engineering | leakage | test selection | model/metric choice>
- **Raw transcript:** `prompts/P-N_<slug>.md`

**Bare prompt (first attempt)**
> ...

**What was wrong with the output**
> ...

**Constrained prompt (what we actually used)**
> ...
> - Schema: <columns, dtypes, row count>
> - Leakage boundary: <what the model may NOT see, and why>
> - Assumptions to verify: <normality / homoscedasticity / collinearity / independence / class balance>
> - Fallback: <what to do if an assumption fails>
> - Output contract: <format expected, so the answer is checkable>

**Output: kept / rejected**
> ...

**Human verification performed**
> ...  ← this is the part that earns the marks

**Landed in the repo at**
> `path/to/file.py:LINES` or `notebooks/...`
```

---

## Entries

### P-1 — **O** · Feature engineering & leakage prevention

**P-1 record (prepared from the available history; drafted with AI assistance; reviewed and accepted by O on 2026-11-21).**
The available chat history is
summarized; the full raw exchange was not retained. See
`prompts/P-1_feature-engineering-leakage.md` for the surviving excerpt and
verification notes.

---

**P-1 — recorded implementation and verification**

- **Author:** O (drafted with AI assistance; reviewed and accepted by O on 2026-11-21) · **Date documented:** 2026-11-21 · **Tool:** AI assistant; exact model/version not retained
- **Module:** 1
- **Decision at stake:** distinguish row-wise feature engineering from transformations that must be fitted on training folds, and avoid timing-unverified model features.
- **Raw transcript:** `prompts/P-1_feature-engineering-leakage.md` (excerpts only; the full earlier exchange was not retained).
- **Bare prompt:** "fix the notebook you know already my tasks"
- **What was missing:** the initial request did not specify the schema, decision-time boundary, or leakage tests. A follow-up review had to use the official Lending Club field definitions and keep fields without explicit timing evidence out of the model.
- **Constrained request applied:** classify transformations as row-wise or fitted; fit imputation, scaling, encoder vocabulary, selection, and resampling inside training folds; do not infer decision-time availability from names or correlations; use only fields whose source definitions establish application, registration, or origination timing; test batch invariance, unfitted state, unseen categories, and feature-timing exclusions.
- **Schema:** Lending Club raw CSV, 2,260,701 rows × 151 columns; filtered cohort 1,004,500 rows.
- **Leakage boundary:** exclude identifiers, target/split fields, post-outcome fields, and features without verified decision-time availability.
- **Assumptions and fallback:** row-wise transforms must not depend on other observations; fit learned steps on training data only; hold timing-unverified features out and tolerate unseen categories at transform time.
- **Output contract:** provide a row-wise/fitted decision table and executable checks.
- **Output kept:** the preprocessing checks plus a conservative feature allowlist. The Lending Club dictionary explicitly supports `annual_inc`, `home_ownership`, `purpose`, and the two FICO range endpoints; the FICO midpoint is derived from those endpoints. Other fields remain held out unless separately documented. The four lender-scorecard/loan-term fields are opt-in for sensitivity analysis after a timing check. The allowlisted financial and credit-score fields have proxy risks; protected-group labels are unavailable for a quantitative fairness audit, so no fairness or deployment claim is made.
- **Verification recorded:** the official [Lending Club Data Dictionary](https://resources.lendingclub.com/LCDataDictionary.xlsx) was checked on 2026-11-21. On a 1,000-row raw sample after applying the leakage blacklist, the previous selector returned 105 features, including 77 raw fields documented as Unverified. The revised selector returns 6 default features (5 source fields plus `fico_mean`) and 11 when the grey-zone sensitivity option is enabled. The focused preprocessing tests pass. Status: drafted with AI assistance; reviewed and accepted by O on 2026-11-21.
- **Landed in:** `docs/01_DATA_DICTIONARY.md`, `docs/03_PREPROCESSING_RATIONALE.md`, `src/config.py`, `src/features/engineering.py`, and `tests/test_preprocessing.py`.

### P-2 — **C** · Statistical test selection & assumption checking

*TODO(C): write this entry using the template above.*

Name the test you intend to use, list its assumptions (normality, equal
variance, independence, collinearity), and demand a fallback for each one that
might fail. This is the exact pattern Ruta et al. measured going from 32.5 % to
92.5 %, so an entry here that shows the bare → constrained iteration is the
strongest evidence available for this criterion.

---

### P-3 — **R** · Model selection, tuning & metric choice

*TODO(R): write this entry using the template above.*

Constrain with the class balance, the cost asymmetry from
`docs/00_PROJECT_CHARTER.md` §2.2, and the requirement that the search budget be
identical across model families. Ask explicitly what metric is appropriate given
the imbalance, and reject the answer if it proposes accuracy.

---

### P-4 — **A** · Out-of-course algorithm & comparison protocol

*TODO(A): write this entry using the template above.*

Constrain with the architecture, the reference paper, the equal-budget
comparison protocol, and an explicit instruction on which split early stopping
may read from. Assistants default to passing the test set as the evaluation set
— if yours does, that is your `AI_AUDIT.md` entry A-4 written for you.

---

### P-5 — **O** · Mixed-ID cohort caching

- **Author:** O (drafted with AI assistance; reviewed and accepted by O on 2026-11-21) · **Date documented:** 2026-11-21 · **Tool:** AI assistant; exact model/version not retained
- **Module:** 1
- **Decision at stake:** preserve identifier values consistently across chunked CSV reads and Parquet caching.
- **Raw transcript:** `prompts/P-5_mixed-id-cohort.md` (error excerpt; the full exchange was not retained).
- **Bare prompt:** O ran the cohort build and supplied the `ArrowInvalid` traceback for ID `39310118`.
- **What was missing:** the chunked reader had no fixed dtype for `id`, so pandas inferred types per chunk.
- **Constrained request applied:** keep `id` as string at every chunk boundary, keep it out of model features, and test that a late string ID survives the Parquet round-trip.
- **Schema:** full Lending Club CSV, 2,260,701 rows; regression fixture contains 200,001 IDs.
- **Leakage boundary:** IDs are metadata and are not predictors.
- **Assumptions and fallback:** identifiers are opaque strings; do not coerce them to numeric. If a value cannot be preserved, fail the regression test instead of silently changing it.
- **Output contract:** stable string dtype and a regression assertion after cache reload.
- **Output kept:** explicit string dtype in the cohort loader and the regression test.
- **Verification recorded:** `tests/test_cohort.py::test_build_cohort_caches_mixed_id_chunks_as_strings` passed; the earlier full cohort rebuild produced 1,004,500 rows. Status: drafted with AI assistance; reviewed and accepted by O on 2026-11-21.
- **Landed in:** `src/data/cohort.py` and `tests/test_cohort.py`.

---

## Disclosure

> **Brief, Red-Flag Modifier 1 — Undisclosed AI Use: −4 points.**
> *"Substantial LLM-generated code/prose omitted from PROMPT_LOG.md."*

Anything substantial that an AI produced — code, prose, repository structure,
analysis — must appear here. Disclosure costs nothing: generative tools are
*"permitted as engineering accelerators"*. Omission costs 4 points.

If any part of this repository's structure or tooling was AI-assisted, add an
entry for it now, before you forget which parts.

### Disclosed AI-assisted work (not counted as P-entries)

| Date | Owner | What the AI assistant produced | Verification performed | Human review | Landed in |
|---|---|---|---|---|---|
| 2026-11-21 | O | First draft of the report sections *Business Scope* and *Data description and exploration* (missing values, imbalanced data, outliers), written from the Module 1 docs. | Every number in the text was cross-checked against `docs/00`–`03` and the cached cohort. | Reviewed and accepted by O, 2026-11-21 | `report/latex/main.tex` §1, §3.1 |
| 2026-11-25 | A | **Week-1 specification** — the whole of `report/Week1_Project_Specification.pdf`, its LaTeX source and Markdown mirror, plus the four exploratory figures `report/figures/fig0*.png`. The assistant also downloaded and checksummed the snapshot and computed every figure quoted in it. | Every number re-derived from the raw CSV in this repository (cohort counts, per-vintage survival rates, split sizes, grade and interest-rate baselines in both metrics); cross-checked against `docs/00` and `docs/02`, which agree. | To be reviewed and signed by A | `report/Week1_Project_Specification.{pdf,md}`, `report/latex/week1_specification.tex` |
| 2026-11-25 | A | **Week-2 deliverable** — `report/latex/week2_baseline.tex` and its PDF, `scripts/run_baseline.py`, the three `report/figures/w2_fig0*.png`, and the rewrite of `docs/05_BASELINE_CARD.md`. | Every figure re-derived from `experiments/results/week2_baseline.json` and `data/interim/cohort.parquet`; an adversarial pass with post-outcome positive controls confirmed the leakage test fires at ROC-AUC 0.92-0.93 and that the reported 0.2095 is clean; 71 tests pass. | To be reviewed and signed by A | `report/Week2_Data_Preparation_and_Baseline.pdf`, `docs/05` |
| 2026-11-25 | A | **Audit of the shared base and its corrections** — four parallel review passes (module 1 data layer, module 2 protocol, reproducibility, governance/consistency) and the resulting fixes to `src/config.py`, `src/data/*`, `src/validation/*`, `src/features/engineering.py`, `src/utils/seeds.py`, `scripts/*`, `tests/*` and `docs/00`–`05`. | `pytest` goes from 66 to 71 passing tests, including four new ones that pin the frozen boundaries and the blacklist-versus-schema match; the raw-file resolution, the blacklist check and the seeding were executed against the real snapshot. The feature-whitelist decision was deliberately **not** taken by the assistant and is left to O. | To be reviewed and signed by A | see `docs/04` §7 and `docs/MEETING_LOG.md` D-5…D-8 |
| 2026-11-25 | R | **Review and correction of the Week-1 and Week-2 reports** — consistency audit against the code, text corrections, `scripts/report_stats.py`, the two sensitivity comparisons added to `scripts/run_baseline.py`, and matching edits to `docs/04`–`05`. | Snapshot SHA-256 matched; `run_baseline.py --extended` and `report_stats.py` re-run with the pinned scikit-learn, pandas and numpy; published baseline figures reproduced. | To be reviewed and signed by R, with O, C and A for their modules | `report/latex/week1_specification.tex`, `report/latex/week2_baseline.tex`, `report/Week1_Project_Specification.md` |
| 2026-11-26 | R | **Module 3, brick 1: experiment tracking** — `src/utils/io.py` (`run_id`, `save_config` with git commit and dirty flag, `save_results`, `load_results`) and the reproducibility tests that cover it. | `pytest`: 77 passed, 1 skipped (torch not installed); the artefact tests write to a temporary folder, never to `experiments/`. | To be reviewed and signed by R | `src/utils/io.py`, `tests/test_reproducibility.py` |
| 2026-11-26 | R | **Module 3, brick 2: hyperparameter search** — `src/automl/pipeline.py` (fold guards that refuse splitter objects, per-fold refit with `clone`, seeded Optuna TPE search without pruning, refit on the training block, validation scoring with a bootstrap interval, leaderboard) and its tests. | `pytest`: 85 passed, 1 skipped; smoke run on the real cohort with the week-2 baseline and the four rolling-origin folds reproduced validation AP 0.2096 [0.2050, 0.2136] against the published 0.2095. | To be reviewed and signed by R | `src/automl/pipeline.py`, `tests/test_automl_pipeline.py` |
| 2026-11-26 | R | **Module 3, brick 3: v0.1 model families** — `src/models/classical.py` (L2 logistic regression, decision tree, Platt-calibrated linear SVM, the `DropCorrelatedColumns` step fitted per training fold, search spaces) and its tests; `src/automl/pipeline.py` now builds the classical families from the feature columns. L1 penalties were dropped after a measured 30–49 s per fit for no AP gain. | `pytest`: 99 passed, 1 skipped; smoke run on the real cohort: all three families fit without warnings, decorrelation reduces 23 encoded columns to 21 (the three FICO columns to one). | To be reviewed and signed by R | `src/models/classical.py`, `src/automl/pipeline.py`, `tests/test_classical.py` |
| 2026-11-26 | R | **Module 3, brick 4: AutoML v0.1 end to end** — `src/automl/experiment.py` (data blocks with the test block dropped at load, approved and extended feature sets, the three references, run recording, seed summary), `src/automl/v0_1.py`, `scripts/run_automl.py`, prediction files in `src/utils/io.py`, the run seed passed to the models, and a presorted fast path for average precision in `bootstrap_ci`/`compare` (`src/evaluation/metrics.py`, module 4, to be reviewed by A). | `pytest`: 105 passed, 1 skipped; the fast path equals sklearn to 1e-12 in a new test, ties included, and `run_baseline.py --extended` reproduces every published week-2 interval exactly; a 2-trial dry run of v0.1 completed on the real cohort (artefacts deleted). | To be reviewed and signed by R; metrics change to be reviewed by A | `src/automl/experiment.py`, `src/automl/v0_1.py`, `scripts/run_automl.py`, `src/utils/io.py`, `src/models/classical.py`, `src/evaluation/metrics.py`, `tests/test_experiment.py`, `tests/test_metrics.py`, `tests/test_reproducibility.py` |
| 2026-11-26 | R | **Module 3, v0.1 run and limitations** — full v0.1 run (3 families × 2 feature sets × 3 seeds, 30 TPE trials each), `scripts/analyse_version.py` (search trace, calibration, slices, rank agreement, read from saved artefacts only), `docs/07_EVALUATION_PROTOCOL.md` (protocol drafted with AI before any result was read; sections 4–5 filled afterwards) and the v0.1 section of `docs/10_LIMITATIONS_LOG.md`. | Run completed without warnings in about 1 h 20 in the pinned `.venv`; every number in doc 10 is printed by `analyse_version.py` and was checked against the run log and the seed summaries; the test block was not read. | To be reviewed and signed by R | `experiments/configs/v0_1__*__20261126.yaml`, `scripts/analyse_version.py`, `docs/07_EVALUATION_PROTOCOL.md`, `docs/10_LIMITATIONS_LOG.md` |
| 2026-11-26 | R | **Module 3, v0.2 code: advanced algorithms** — random forest and LightGBM families with their search spaces in `src/models/classical.py`, `src/automl/v0_2.py` (cites doc 10 L1.1–L1.5; adds the v0.1 logreg as a reference), `_git_state` ignoring untracked files in `src/utils/io.py`, and tests. Disclosure: the timing screen used to choose the families (RF, HistGradientBoosting, LightGBM, XGBoost at default settings) also printed their validation AP; no hyperparameter was taken from it, but it may have influenced the choice of families. | `pytest`: 109 passed, 1 skipped; random forest same-seed probabilities equal to 6e-17 (parallel summation order), so the test uses 1e-12; a 2-trial, 1-seed dry run completed on the real cohort in 6 min (artefacts deleted). The full v0.2 run is not launched yet. | To be reviewed and signed by R | `src/models/classical.py`, `src/automl/v0_2.py`, `src/utils/io.py`, `tests/test_classical.py` |
| 2026-11-26 | R | **Module 3, v0.2 run** — full run launched by R (2 families × 2 feature sets × 3 seeds, 30 TPE trials each); AI read the run output and the result files and drafted the interpretation. | All 12 configs record commit `fd7bc17` with `dirty: false`; numbers checked against the run log and the result JSON files; the test block was not read. | To be reviewed and signed by R | `experiments/configs/v0_2__*__20261126.yaml` |
| 2026-11-26 | R | **Module 3, v0.2 limitations** — `scripts/analyse_version.py` generalised to every version (v0.2 compared with the v0.1 logreg), the v0.2 section of `docs/10_LIMITATIONS_LOG.md` (six measured limitations, the timing-screen disclosure) and the v0.2 column of doc 07 section 5. | The v0.1 output of the generalised script is identical to the recorded `v0_1_analysis.log`; every v0.2 number is printed by `analyse_version.py --version v0_2` or the run log; the test block was not read. | To be reviewed and signed by R | `scripts/analyse_version.py`, `docs/10_LIMITATIONS_LOG.md`, `docs/07_EVALUATION_PROTOCOL.md` |
| 2026-11-26 | R | **Module 3, v0.3 code: ensemble** — `src/models/ensemble.py` (out-of-fold predictions on the four disjoint rolling-origin windows, average and stacking combiners, forward-chained fold scores, `diversity_report`), `src/automl/v0_3.py` (members logreg, random forest, LightGBM with their recorded hyperparameters, no new search, LightGBM v0.2 as the reference to beat), the optional `extra` field in `record_version`, and tests. | `pytest`: 117 passed, 1 skipped, including an end-to-end v0.3 test on synthetic recorded runs; no run on the real cohort yet. | To be reviewed and signed by R | `src/models/ensemble.py`, `src/automl/v0_3.py`, `src/automl/experiment.py`, `tests/test_ensemble.py` |
| 2026-11-26 | R | **Module 3, v0.3 run** — full run launched by R (average and stacking × 2 feature sets × 3 seeds, no search); AI read the run output and the stacking weights and diversity fields of the result files, and drafted the interpretation. | All 12 configs record commit `98cdc5e` with `dirty: false`; numbers checked against the run log and the result JSON files; the test block was not read. | To be reviewed and signed by R | `experiments/configs/v0_3__*__20261126.yaml` |
| 2026-11-26 | R | **Module 3, v0.3 limitations** — v0.3 section of `docs/10_LIMITATIONS_LOG.md` (design, five measured limitations, the negative-result statement), v0.3 column of doc 07 section 5, `scripts/analyse_version.py` extended to a version without search. | The v0.1 output of the script is still identical to the recorded log; every v0.3 number is printed by `analyse_version.py --version v0_3` or read from the result files; the test block was not read. | To be reviewed and signed by R | `docs/10_LIMITATIONS_LOG.md`, `docs/07_EVALUATION_PROTOCOL.md`, `scripts/analyse_version.py` |
| 2026-11-26 | R | **Module 3 → 4 hand-off note** — `docs/HANDOFF_M3_TO_M4.md`: numbers to beat, how to plug v0.4 into the harness, three traps (early stopping on validation, fold scores on unmatched windows, calibration under the prior shift), the limitation v0.4 should cite (L3.1). | Every number cross-checked against doc 10 and the run logs; the early-stopping wording was checked in `src/models/deep.py`. | To be reviewed and signed by R | `docs/HANDOFF_M3_TO_M4.md` |
| 2026-11-17 | A | **Repository scaffolding** — the initial directory tree, document templates, test stubs and helper signatures (commit `3132c82`). | Structure checked against the brief's required archive layout; every template still carries its TODO markers, and `scripts/check_compliance.py` enforces the mandatory paths. | Reviewed and accepted by A | repository-wide |
| 2026-11-21 | O | `plot_missingness`, `plot_class_balance`, `plot_target_over_time` (Wilson 95 % intervals), their unit tests, and notebook 2.1 §4.1. | Per-year positive rates recomputed from `data/interim/cohort.parquet`; unit tests pass. | Reviewed and accepted by O, 2026-11-21 | `src/utils/plotting.py`, `tests/test_plotting_m1.py`, `report/figures/target_over_time.png` |
