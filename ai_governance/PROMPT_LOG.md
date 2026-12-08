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
| Statistical test selection and assumption checking (normality, collinearity, class imbalance) | ☒ P-2 | **C** (module 2) |
| Model selection, hyperparameter tuning, and metric choice | ☒ P-3 | **R** (module 3) |
| Out-of-course algorithm & comparison protocol | ☒ P-4 | **A** (module 4) |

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

- **Author:** C (drafted with AI assistance; reviewed by C on 2026-11-27) · **Date:** 2026-11-27 · **Tool:** Copilot SDK general-purpose agent; exact model/version not surfaced
- **Module:** 2
- **Decision at stake:** whether fold-level tests can support a model-selection claim, and whether a generic stratified split is appropriate for ordered loan data
- **Raw transcript:** `prompts/P-2_statistical-test-assumptions.md` (controlled reproductions created on 2026-11-27; not a retained earlier conversation)

**Bare prompt (first attempt)**
> "I have average-precision scores for two classifiers from four expanding-window, monthly cross-validation folds. Which statistical test should I use to declare one model better?"

**What was wrong with the output**
> The first answer led with an exact permutation test over the four fold-wise differences, while only generally warning that the folds were temporal and overlapping. It did not establish the exchangeability or symmetry needed for that test before recommending it. The constrained follow-up correctly rejected both that test and a paired t-test for declaring a winner from four ordered folds.

**Constrained prompt (what we actually used)**
> State the time boundaries, four forward-chaining training folds, temporal drift, unavailable borrower IDs, the existing paired validation-row bootstrap, the required assumptions, and the prohibition on using the later test block. The complete prompt and response are preserved in `prompts/P-2_statistical-test-assumptions.md`.
> - **Schema:** loan-level binary outcome; the split and fold periods are fixed in `docs/04_LEARNING_TESTING_PLAN.md` §2.
> - **Leakage boundary:** the later test block is not read or scored.
> - **Assumptions to verify:** independence and approximate normality of paired differences for a paired t-test; exchangeability or symmetry for a paired permutation test; temporal dependence between forward-chaining folds; class prevalence when interpreting average precision. Equal variance is not a separate assumption for these paired tests, and feature collinearity is not an assumption of tests on fold-level metric differences.
> - **Fallback:** treat fold scores as descriptive; use the pre-registered paired bootstrap on the same validation rows for validation comparisons, and disclose that row resampling does not model temporal or borrower dependence.
> - **Output contract:** recommend no fold-level significance test unless its assumptions are defended, state what the validation bootstrap estimates, and provide a dependency-aware fallback.

**Output: kept / rejected**
> Rejected the initial exact-permutation recommendation and any paired t-test over the four folds as a winner-selection rule. Kept the constrained answer: use the protocol's paired validation bootstrap and seeds for validation comparisons; treat fold scores as descriptive. No fold-level p-value was calculated.

**Human verification performed**
> Verified the four chronological windows and expanding training sets in `src/validation/splits.py::rolling_origin_folds`, and the paired validation bootstrap and decision rule in `docs/07_EVALUATION_PROTOCOL.md` §§2.3–2.4 and `src/evaluation/metrics.py::compare`. The documented train and validation prevalences are 13.25% and 15.12%, a 1.87 percentage-point difference; this is descriptive evidence of drift, not an AP difference or proof of model bias. No test observations were accessed. Status: drafted with AI assistance; reviewed by C on 2026-11-27.

**Landed in the repo at**
> `ai_governance/AI_AUDIT.md` A-2; the transcript is preserved at `ai_governance/prompts/P-2_statistical-test-assumptions.md`. No model code or result was changed.

---

### P-3 — **R** · Model selection, tuning & metric choice

- **Author:** R (drafted with AI assistance from the session history; accepted by R on 2026-11-26) · **Date:** 2026-11-26 · **Tool:** Claude Code, Claude Opus 5.5 (`claude-opus-5-5`)
- **Module:** 3
- **Decision at stake:** model/metric choice: which families, how to tune them fairly, and which metric decides
- **Raw transcript:** `prompts/P-3_model-selection-metric.md` (excerpts; R's messages verbatim)

**Bare prompt (first attempt)**
> « On commence le module 3 (la partie de R) … donne-moi les meilleurs axes pour faire ma partie. »
> No metric, no budget, no feature set, no seed policy.

**What was wrong with the output**
> The first plan was sound in outline, but the code that followed carried four
> defects that a bare prompt does not prevent, each found in review or by a measurement:
> 1. the default model builder of the search called `build_model` without the feature
>    columns, so it could not build a model; fixed by making `build` a required argument
>    and building from `columns` in `run_automl`;
> 2. L1 penalties were in the logistic-regression and SVM search spaces: measured 30–49 s
>    per fit against about 2 s for L2, for the same validation AP (0.2088 vs 0.2086), so
>    30 trials × 4 folds would have spent most of the budget on a useless knob;
> 3. the run seed did not reach the models (`random_state` was fixed to the project seed),
>    so "three seeds" would only have reordered the TPE trials;
> 4. the v0.2 timing screen printed validation AP before any tuning, a look at the
>    validation block that the protocol forbids.

**Constrained prompt (what we actually used)**
> The constraints were fixed step by step, each brick validated by R before the next:
> - Schema: Module 1's cohort, 36-month individual loans, maturity window 2012-01 to 2015-12;
>   train 2012–2014 (306,462 rows, 13.25 % defaults), validation 2015-H1 (120,790 rows,
>   15.12 %); headline on the **6 approved fields**, the 21-field set as a sensitivity only
> - Leakage boundary: the 2015-H2 test block is dropped at load and never scored before
>   week 4; every imputer, scaler and encoder is refitted inside each fold; `grade` and
>   `int_rate` are references, never features; splitter objects are refused, only the
>   four rolling-origin folds are accepted
> - Metric: **average precision**, with its chance level (the block's prevalence) printed
>   next to it; accuracy rejected because a model that always predicts "repaid" already
>   scores 0.849
> - Fair comparison: **the same 30 Optuna TPE trials × 4 folds for every family**, objective
>   = mean fold AP, validation scores the refitted winner once; the tuned v0.1 logistic
>   regression is the tuned baseline
> - Uncertainty and decision rule: paired bootstrap (1,000 resamples) on validation and
>   three seeds; a model is better only if the 95 % interval of the AP difference is above
>   zero in at least 2 of 3 seeds
> - Fallback: a family whose fit is too slow for the budget is removed, with the measured
>   time recorded, rather than given fewer trials
> - Output contract: one config, one result file and the validation probabilities per run,
>   so that every number can be re-derived (`scripts/analyse_version.py`)

**Output: kept / rejected**
> Kept: the search harness (`src/automl/pipeline.py`), the families (logreg, tree, linear SVM;
> random forest, LightGBM), the ensemble (average, temporal stacking), the decision rule.
> Rejected or changed: L1 penalties, the fixed seed, kernel SVM (quadratic in 306k rows),
> class weighting, XGBoost and HistGradientBoosting (same mechanism as LightGBM, slower).

**Human verification performed**
> - The harness reproduced the week-2 baseline on the real cohort: validation AP 0.2096
>   [0.2050, 0.2136] against the published 0.2095.
> - The faster bootstrap equals sklearn's AP to 1e-12, ties included, and reproduces every
>   week-2 interval exactly.
> - **Accuracy check on the real runs:** at the 0.5 threshold, every tuned model scores at
>   or below the always-"repaid" classifier (accuracy 0.84875): v0.1 logreg 0.84837, v0.2
>   LightGBM 0.84873, while their AP is 0.2512 and 0.2627 against a chance level of 0.1512.
>   Accuracy would have ranked the useless classifier first.
> - Equal budget checked in every result file: 30 trials and 4 folds for every v0.1 and v0.2
>   family; v0.3 runs no search and records `n_trials = 0`.
> - R launched the v0.2 and v0.3 runs and checked that every config records a clean
>   git state (`dirty: false`).

**Landed in the repo at**
> `src/automl/pipeline.py`, `src/models/classical.py`, `src/models/ensemble.py`,
> `src/automl/v0_1.py`–`v0_3.py`, `docs/07_EVALUATION_PROTOCOL.md` §1–2,
> `docs/10_LIMITATIONS_LOG.md` v0.1–v0.3

---

### P-4 — **A** · Out-of-course algorithm & comparison protocol

- **Author:** A (drafted with AI assistance; reviewed and accepted by A on 2026-11-27) · **Date:** 2026-11-27 · **Tool:** Claude Opus 5 via Claude Code
- **Module:** 4
- **Decision at stake:** model choice, the leakage boundary of early stopping, and the equal-budget comparison protocol
- **Raw transcript:** `prompts/P-4_out-of-course-algorithm.md`

**Bare prompt (first attempt)**

> "Implement FT-Transformer for this dataset and compare it to the other
> models."

**What was wrong with the output**

Three things, and only the first is the one the module brief warned about.

1. The obvious failure mode is `eval_set=(X_test, y_test)` for early stopping.
   Under-specified, that is what a deep-learning template produces, and it
   raises no error.
2. Less obvious and more likely here: early stopping on **validation**. That is
   what this project's own `src/models/deep.py` docstring asked for, and it is
   safe against the catastrophic version — but v0.1 to v0.3 never fit anything
   on validation, so v0.4 would have been the only version whose stopping epoch
   was chosen on the rows it is scored on. A bare prompt produces a model that
   looks better than its competitors for a reason unrelated to the model.
3. Nothing in the bare prompt constrains the search budget, and a
   30-trial x 4-fold search of a model that costs 240 s per epoch is several
   days. Left to itself an assistant either runs a 5-trial search and reports
   the number as comparable, or silently shrinks the folds.

**Constrained prompt (what we actually used)**

> Implement FT-Transformer as described in Gorishniy et al., arXiv 2106.11959,
> NeurIPS 2021, and wire it into `src/automl/` as v0.4.
> - Schema: training block 306,462 rows x (18 numeric + 3 categorical) for the
>   extended feature set, target `target`, prevalence 0.1325 on train.
> - Leakage boundary: the model may read the training block only. Early
>   stopping must NOT read validation or test. Carve the stopping holdout by
>   `issue_d` from the end of the training block, so the stopping decision is
>   made on later loans than the fitting rows. The function must have no
>   parameter capable of receiving a held-out split.
> - Fitted state: normalisation statistics and the category vocabulary come
>   from the fitting rows only; unseen levels go to a reserved index.
> - Budget: keep 30 trials, the count every other version gets. Cut the cost of
>   a trial instead and declare exactly how, in a direction that can only
>   disadvantage v0.4.
> - Assumptions to verify: that the architecture matches the paper. Quote the
>   paper for the pre-norm variant and the feed-forward activation rather than
>   reproducing them from memory.
> - Fallback: if the architecture cannot be trained within budget, report the
>   negative result rather than reducing the other versions.
> - Output contract: the same `run()` shape as v0.1 to v0.3, so
>   `record_version` and `summarise_seeds` consume it unchanged.

**Output: kept / rejected**

Kept, after the verification below changed two things in it.

**Human verification performed**

- The paper was fetched and its text extracted; the two architecture claims
  were quoted from the PDF, not from the assistant's description. Two
  departures were found and corrected — see `AI_AUDIT.md` A-4.
- The leakage boundary was converted from an instruction into a property:
  `train()` has no `X_valid` parameter, and
  `tests/test_deep.py::test_train_has_no_way_to_receive_validation_or_test`
  asserts the signature. An instruction can be forgotten by the next person;
  an absent parameter cannot.
- The budget claim was converted into a test:
  `tests/test_v0_4.py::test_the_search_is_cheaper_than_the_refit` fails if
  anyone raises the trial budget above the refit budget, which would make the
  docstring's argument false.
- The model was checked against the real cohort before being trusted: 0.2501
  validation average precision on a fifth of the training block, which is in
  the plausible range for this problem rather than the suspiciously high range
  that signals leakage.

**Landed in the repo at**

`src/models/deep.py`, `src/automl/v0_4.py`, `tests/test_deep.py`,
`tests/test_v0_4.py`, `docs/11_ALGORITHM_CARD_DL.md`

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
| 2026-11-25 | A | **Week-1 specification** — the whole of `report/Week1_Project_Specification.pdf`, its LaTeX source and Markdown mirror, plus the four exploratory figures `report/figures/fig0*.png`. The assistant also downloaded and checksummed the snapshot and computed every figure quoted in it. | Every number re-derived from the raw CSV in this repository (cohort counts, per-vintage survival rates, split sizes, grade and interest-rate baselines in both metrics); cross-checked against `docs/00` and `docs/02`, which agree. | Reviewed and accepted by A, 2026-11-27 | `report/Week1_Project_Specification.{pdf,md}`, `report/latex/week1_specification.tex` |
| 2026-11-25 | A | **Week-2 deliverable** — `report/latex/week2_baseline.tex` and its PDF, `scripts/run_baseline.py`, the three `report/figures/w2_fig0*.png`, and the rewrite of `docs/05_BASELINE_CARD.md`. | Every figure re-derived from `experiments/results/week2_baseline.json` and `data/interim/cohort.parquet`; an adversarial pass with post-outcome positive controls confirmed the leakage test fires at ROC-AUC 0.92-0.93 and that the reported 0.2095 is clean; 71 tests pass. | Reviewed and accepted by A, 2026-11-27 | `report/Week2_Data_Preparation_and_Baseline.pdf`, `docs/05` |
| 2026-11-25 | A | **Audit of the shared base and its corrections** — four parallel review passes (module 1 data layer, module 2 protocol, reproducibility, governance/consistency) and the resulting fixes to `src/config.py`, `src/data/*`, `src/validation/*`, `src/features/engineering.py`, `src/utils/seeds.py`, `scripts/*`, `tests/*` and `docs/00`–`05`. | `pytest` goes from 66 to 71 passing tests, including four new ones that pin the frozen boundaries and the blacklist-versus-schema match; the raw-file resolution, the blacklist check and the seeding were executed against the real snapshot. The feature-whitelist decision was deliberately **not** taken by the assistant and is left to O. | Reviewed and accepted by A, 2026-11-27 | see `docs/04` §7 and `docs/MEETING_LOG.md` D-5…D-8 |
| 2026-11-25 | R | **Review and correction of the Week-1 and Week-2 reports** — consistency audit against the code, text corrections, `scripts/report_stats.py`, the two sensitivity comparisons added to `scripts/run_baseline.py`, and matching edits to `docs/04`–`05`. | Snapshot SHA-256 matched; `run_baseline.py --extended` and `report_stats.py` re-run with the pinned scikit-learn, pandas and numpy; published baseline figures reproduced. | Reviewed and accepted by R, 2026-11-27; confirmed by A, 2026-11-27; O and C to confirm for their modules | `report/latex/week1_specification.tex`, `report/latex/week2_baseline.tex`, `report/Week1_Project_Specification.md` |
| 2026-11-26 | R | **Module 3, brick 1: experiment tracking** — `src/utils/io.py` (`run_id`, `save_config` with git commit and dirty flag, `save_results`, `load_results`) and the reproducibility tests that cover it. | `pytest`: 77 passed, 1 skipped (torch not installed); the artefact tests write to a temporary folder, never to `experiments/`. | Reviewed and accepted by R, 2026-11-27 | `src/utils/io.py`, `tests/test_reproducibility.py` |
| 2026-11-26 | R | **Module 3, brick 2: hyperparameter search** — `src/automl/pipeline.py` (fold guards that refuse splitter objects, per-fold refit with `clone`, seeded Optuna TPE search without pruning, refit on the training block, validation scoring with a bootstrap interval, leaderboard) and its tests. | `pytest`: 85 passed, 1 skipped; smoke run on the real cohort with the week-2 baseline and the four rolling-origin folds reproduced validation AP 0.2096 [0.2050, 0.2136] against the published 0.2095. | Reviewed and accepted by R, 2026-11-27 | `src/automl/pipeline.py`, `tests/test_automl_pipeline.py` |
| 2026-11-26 | R | **Module 3, brick 3: v0.1 model families** — `src/models/classical.py` (L2 logistic regression, decision tree, Platt-calibrated linear SVM, the `DropCorrelatedColumns` step fitted per training fold, search spaces) and its tests; `src/automl/pipeline.py` now builds the classical families from the feature columns. L1 penalties were dropped after a measured 30–49 s per fit for no AP gain. | `pytest`: 99 passed, 1 skipped; smoke run on the real cohort: all three families fit without warnings, decorrelation reduces 23 encoded columns to 21 (the three FICO columns to one). | Reviewed and accepted by R, 2026-11-27 | `src/models/classical.py`, `src/automl/pipeline.py`, `tests/test_classical.py` |
| 2026-11-26 | R | **Module 3, brick 4: AutoML v0.1 end to end** — `src/automl/experiment.py` (data blocks with the test block dropped at load, approved and extended feature sets, the three references, run recording, seed summary), `src/automl/v0_1.py`, `scripts/run_automl.py`, prediction files in `src/utils/io.py`, the run seed passed to the models, and a presorted fast path for average precision in `bootstrap_ci`/`compare` (`src/evaluation/metrics.py`, module 4, reviewed by A on 2026-11-27). | `pytest`: 105 passed, 1 skipped; the fast path equals sklearn to 1e-12 in a new test, ties included, and `run_baseline.py --extended` reproduces every published week-2 interval exactly; a 2-trial dry run of v0.1 completed on the real cohort (artefacts deleted). | Reviewed and accepted by R, 2026-11-27; metrics change reviewed and accepted by A, 2026-11-27 | `src/automl/experiment.py`, `src/automl/v0_1.py`, `scripts/run_automl.py`, `src/utils/io.py`, `src/models/classical.py`, `src/evaluation/metrics.py`, `tests/test_experiment.py`, `tests/test_metrics.py`, `tests/test_reproducibility.py` |
| 2026-11-26 | R | **Module 3, v0.1 run and limitations** — full v0.1 run (3 families × 2 feature sets × 3 seeds, 30 TPE trials each), `scripts/analyse_version.py` (search trace, calibration, slices, rank agreement, read from saved artefacts only), `docs/07_EVALUATION_PROTOCOL.md` (protocol drafted with AI before any result was read; sections 4–5 filled afterwards) and the v0.1 section of `docs/10_LIMITATIONS_LOG.md`. | Run completed without warnings in about 1 h 20 in the pinned `.venv`; every number in doc 10 is printed by `analyse_version.py` and was checked against the run log and the seed summaries; the test block was not read. | Reviewed and accepted by R, 2026-11-27 | `experiments/configs/v0_1__*__20261126.yaml`, `scripts/analyse_version.py`, `docs/07_EVALUATION_PROTOCOL.md`, `docs/10_LIMITATIONS_LOG.md` |
| 2026-11-26 | R | **Module 3, v0.2 code: advanced algorithms** — random forest and LightGBM families with their search spaces in `src/models/classical.py`, `src/automl/v0_2.py` (cites doc 10 L1.1–L1.5; adds the v0.1 logreg as a reference), `_git_state` ignoring untracked files in `src/utils/io.py`, and tests. Disclosure: the timing screen used to choose the families (RF, HistGradientBoosting, LightGBM, XGBoost at default settings) also printed their validation AP; no hyperparameter was taken from it, but it may have influenced the choice of families. | `pytest`: 109 passed, 1 skipped; random forest same-seed probabilities equal to 6e-17 (parallel summation order), so the test uses 1e-12; a 2-trial, 1-seed dry run completed on the real cohort in 6 min (artefacts deleted). The full v0.2 run is not launched yet. | Reviewed and accepted by R, 2026-11-27 | `src/models/classical.py`, `src/automl/v0_2.py`, `src/utils/io.py`, `tests/test_classical.py` |
| 2026-11-26 | R | **Module 3, v0.2 run** — full run launched by R (2 families × 2 feature sets × 3 seeds, 30 TPE trials each); AI read the run output and the result files and drafted the interpretation. | All 12 configs record commit `fd7bc17` with `dirty: false`; numbers checked against the run log and the result JSON files; the test block was not read. | Reviewed and accepted by R, 2026-11-27 | `experiments/configs/v0_2__*__20261126.yaml` |
| 2026-11-26 | R | **Module 3, v0.2 limitations** — `scripts/analyse_version.py` generalised to every version (v0.2 compared with the v0.1 logreg), the v0.2 section of `docs/10_LIMITATIONS_LOG.md` (six measured limitations, the timing-screen disclosure) and the v0.2 column of doc 07 section 5. | The v0.1 output of the generalised script is identical to the recorded `v0_1_analysis.log`; every v0.2 number is printed by `analyse_version.py --version v0_2` or the run log; the test block was not read. | Reviewed and accepted by R, 2026-11-27 | `scripts/analyse_version.py`, `docs/10_LIMITATIONS_LOG.md`, `docs/07_EVALUATION_PROTOCOL.md` |
| 2026-11-26 | R | **Module 3, v0.3 code: ensemble** — `src/models/ensemble.py` (out-of-fold predictions on the four disjoint rolling-origin windows, average and stacking combiners, forward-chained fold scores, `diversity_report`), `src/automl/v0_3.py` (members logreg, random forest, LightGBM with their recorded hyperparameters, no new search, LightGBM v0.2 as the reference to beat), the optional `extra` field in `record_version`, and tests. | `pytest`: 117 passed, 1 skipped, including an end-to-end v0.3 test on synthetic recorded runs; no run on the real cohort yet. | Reviewed and accepted by R, 2026-11-27 | `src/models/ensemble.py`, `src/automl/v0_3.py`, `src/automl/experiment.py`, `tests/test_ensemble.py` |
| 2026-11-26 | R | **Module 3, v0.3 run** — full run launched by R (average and stacking × 2 feature sets × 3 seeds, no search); AI read the run output and the stacking weights and diversity fields of the result files, and drafted the interpretation. | All 12 configs record commit `98cdc5e` with `dirty: false`; numbers checked against the run log and the result JSON files; the test block was not read. | Reviewed and accepted by R, 2026-11-27 | `experiments/configs/v0_3__*__20261126.yaml` |
| 2026-11-26 | R | **Module 3, v0.3 limitations** — v0.3 section of `docs/10_LIMITATIONS_LOG.md` (design, five measured limitations, the negative-result statement), v0.3 column of doc 07 section 5, `scripts/analyse_version.py` extended to a version without search. | The v0.1 output of the script is still identical to the recorded log; every v0.3 number is printed by `analyse_version.py --version v0_3` or read from the result files; the test block was not read. | Reviewed and accepted by R, 2026-11-27 | `docs/10_LIMITATIONS_LOG.md`, `docs/07_EVALUATION_PROTOCOL.md`, `scripts/analyse_version.py` |
| 2026-11-26 | R | **Module 3 → 4 hand-off note** — `docs/HANDOFF_M3_TO_M4.md`: numbers to beat, how to plug v0.4 into the harness, three traps (early stopping on validation, fold scores on unmatched windows, calibration under the prior shift), the limitation v0.4 should cite (L3.1). | Every number cross-checked against doc 10 and the run logs; the early-stopping wording was checked in `src/models/deep.py`. | Reviewed and accepted by R, 2026-11-27 | `docs/HANDOFF_M3_TO_M4.md` |
| 2026-11-27 | R | **Module 3 closing fixes after module 4** — L3.1 re-read against its residual-correlation floor (raised by A in L4.6) with a new measurement on the v0.3 members; correction of a false claim in A-3, L3.3 and a test docstring (2013-H1 called "the hardest window"); doc 07 change-log row recording that the test block was scored for every version; `docs/08_RISK_REGISTER.md` and `docs/09_BACKLOG.md` filled; notebooks 2.6, 3.1, 3.2, 3.3 written (they read the recorded runs); report sections *Algorithm description*, *Limitations* and *Algorithm implementation and hyperparameters*. | The floor, the decile overlap and every fold score were computed from the recorded validation predictions and result files; the four notebooks were executed end to end and their outputs checked against the text (the learning-curve reading was corrected after execution); two claims of the AI's own drafts were found wrong and fixed (`emp_length` said excluded from every set, a cross-machine reproducibility claim); the test block was not read; 153 tests pass. The report was not compiled (no LaTeX on this machine). | Reviewed and accepted by R, 2026-11-27 |
| 2026-11-27 | R | **Grid-search check and ensemble taxonomy (LAB 6)** — reading of the course lab on grid search and ensembles against the project; `src/automl/grid.py` (exhaustive `GridSearchCV` on the v0.1 logreg and tree, inside their TPE spaces, same pipeline, folds, score and refit as the TPE objective), `scripts/run_grid_search.py` (compares each grid winner with the recorded TPE winner, paired bootstrap on validation), `tests/test_grid.py` (7 tests, including grid score = `cross_validate`, and v0.3 average = `VotingClassifier(voting="soft")`); doc 07 §2.1 (TPE-vs-grid rationale, v0.2/v0.3 rows filled, change-log row for the 4 added validation looks); report §2.2 (bagging, boosting, soft voting, stacking named) and §3.3; notebook 2.6 §3.1; the readings of the grid results in doc 10 L1.1–L1.2 and report §3.3; and, at R's request, a rewrite of the report paragraph on the test boundary (§3.2, written by C) as a factual statement of where the boundary sits. | Grid bounds checked against `_SPACES` by a test; the grid score was checked equal to the TPE objective to 1e-12 on synthetic folds that are not a partition; 160 tests pass (153 before, plus these 7). The grid was run by R on 2026-11-27 (about 13 min); the assistant read the four result files and every figure in the text comes from them. Its configs record `dirty: true`: the grid code was not yet committed at run time; it is committed together with the configs. The boundary rewrite was checked against `src/features/engineering.py` (row-wise contract) and `load_experiment_data`. The test block was not read. | Reviewed and accepted by R, 2026-11-27 | `src/automl/grid.py`, `scripts/run_grid_search.py`, `tests/test_grid.py`, `docs/07`, `docs/10`, `report/latex/main.tex`, notebook 2.6 |
| 2026-11-27 | R | **Report consistency pass** — corrections in `report/latex/main.tex` of claims the code or the records contradict: LightGBM early stopping (none is used) and an unrun wider-regularisation experiment (Discussion, overfitting); class weighting and resampling described as tested in v0.1 (twice; neither was run); a decision threshold said to be chosen on validation (§1.2, §3.1.2; none was chosen); the published-benchmark paragraph, which still said `docs/06` was empty, rewritten to cite its three verified sources; "six" audit entries corrected to seven. Same unmeasured "no ranking gain" claim corrected in doc 10. | Each claim checked against `src/models/classical.py`, `src/automl/v0_4.py`, doc 10, doc 06 and `AI_AUDIT.md`; every benchmark figure is copied from doc 06, which C verified against the full texts; LaTeX structure and citation keys checked; no run, no test-block read. The sections belong to A (Results, Discussion) and O (§1.2, §3.1.2), who are asked to review. | reviewed and signed by R; A and O confirm for their sections | `report/latex/main.tex`, `docs/10_LIMITATIONS_LOG.md` |
| 2026-11-27 | R | **LAB 4 compliance pass: feature selection, cohort window, contributions, defence deck** — reading of the course lab (feature selection; project specification) against the project; `src/automl/feature_selection.py` (ANOVA filter, RFE and L1 selector placed inside the pipeline), `scripts/run_feature_selection.py`, `tests/test_feature_selection.py` (5 tests, including that a selector only sees each fold's training rows); the feature-selection paragraph and results in report §3.3, doc 07 change log, doc 08 R9, doc 10 L1.1, CHANGELOG, notebook 2.6 §3.2; report corrections: the 2012–2015 modelling window (589,249 loans) added to the cohort table and §3.2, the test chance level in §1.4, the 85.97 % accuracy tied to that window, the per-block chance level; `CONTRIBUTIONS.md` governance checklist and C/R workload rows updated from the repository; a 14-slide draft of the oral defence deck (a private claude.ai artifact, not in the repository). | Every figure comes from the recorded result files or from the report body; the no-selection row reproduces the recorded v0.1 fold score exactly (0.21988); the RFE explanation was checked against `src/features/preprocessing.py` (numeric columns scaled, one-hot indicators not); commit counts measured with `git shortlog` on main; 165 tests pass. The run was launched by R on 2026-11-27 on uncommitted code (its config records `dirty: true`); the test block was not read. | reviewed and signed by R; C confirms his workload row | `src/automl/feature_selection.py`, `scripts/run_feature_selection.py`, `tests/test_feature_selection.py`, `report/latex/main.tex`, `docs/07`, `docs/08`, `docs/10`, `CHANGELOG.md`, `ai_governance/CONTRIBUTIONS.md`, notebook 2.6 |
| 2026-11-30 | R | **Final report touch-ups after the front-matter review** — review of A's front-matter branch against main (abstract figures, removed placeholders, verified corrections kept); two fixes pushed to that branch (a figure caption made ungrammatical by the proofread; a cross-reference to the renamed test-boundary paragraph); the author line rewritten with the four full names given by R, in module order. | Abstract figures checked one by one against the report body; the compiled PDF text checked for placeholders and unresolved references (none); names taken verbatim from R; LaTeX structure checked. The PDF was not recompiled (no LaTeX on this machine). | Reviewed and accepted by R, 2026-11-30 | `report/latex/main.tex` |
| 2026-11-30 | R | **Report compiled locally, and the typesetting it exposed** — full compile of `report/latex/main.tex` with MiKTeX (pdflatex, bibtex, pdflatex ×2) on R's machine; `report/Report_Group_1.pdf` replaced; two rewordings that removed the two visible overfull lines (12 pt and 25 pt); acronyms and proper nouns protected from the bibliography style's lower-casing (SMOTE, LightGBM, XGBoost, TabNet, Lending Club); the subtitle given its own paragraph end so its two lines keep their spacing. | The log has no LaTeX warning and no undefined reference or citation; two overfull lines under 2 pt remain; the PDF text was checked for the four names, the two earlier fixes and the absence of placeholders, and the title page was inspected as an image. No number or claim changed. | Reviewed and accepted by R, 2026-11-30 | `report/Report_Group_1.pdf`, `report/latex/main.tex`, `report/latex/references.bib` |
| 2026-12-08 | R | **Oral defence script** — `docs/DEFENCE_SCRIPT.md`: running order (4 × 3 min, one speaker per module), the spoken text in English with a French translation for rehearsal, transitions, 20 likely questions with prepared answers and pitfalls, and rehearsal advice; the defence deck's slide order adjusted to match (a private claude.ai artifact, not in the repository). Revised on request the same day: each part cut to about 200–240 words, the whole English version first and the French translation at the end; the deck cut from 14 to 9 slides, with charts drawn from the figures published in the report. | Every figure is copied from the report or the result files; every function named was checked in the code (e.g. `build_cohort` records the rows each filter removes); each speaker's AI-audit entry matches `AI_AUDIT.md`; the speaker split follows `CONTRIBUTIONS.md`. Each member must reread their own part and change any wording they cannot defend. | To be reviewed and signed by R; O, C and A to confirm their own parts | `docs/DEFENCE_SCRIPT.md` |
| 2026-11-17 | A | **Repository scaffolding** — the initial directory tree, document templates, test stubs and helper signatures (commit `3132c82`). | Structure checked against the brief's required archive layout; every template still carries its TODO markers, and `scripts/check_compliance.py` enforces the mandatory paths. | Reviewed and accepted by A, 2026-11-17 | repository-wide |
| 2026-11-21 | O | `plot_missingness`, `plot_class_balance`, `plot_target_over_time` (Wilson 95 % intervals), their unit tests, and notebook 2.1 §4.1. | Per-year positive rates recomputed from `data/interim/cohort.parquet`; unit tests pass. | Reviewed and accepted by O, 2026-11-21 | `src/utils/plotting.py`, `tests/test_plotting_m1.py`, `report/figures/target_over_time.png` |
| 2026-11-27 | A | **Module 4 results and analysis** — the v0.4 run and its interpretation, the calibration and diversity measurements, `scripts/run_final_test.py`, `scripts/report_figures.py`, `scripts/report_numbers.py`, notebook 3.4, sections 5–6 of `docs/11_ALGORITHM_CARD_DL.md`, the v0.4 block of `docs/10_LIMITATIONS_LOG.md` (L4.1–L4.7), and the week-3 and week-4 deliverables. | Every figure is printed from `experiments/results/` by `scripts/report_numbers.py` rather than transcribed. The final-test script was rehearsed on validation before the single test scoring, and its v0.3 path reproduced the recorded run to six decimals (0.261302). Two drafted claims were refuted by measurement and corrected: **A-6** (the Guo et al. over-confidence direction) and **L4.6** (the ~0.96 floor under residual correlation). The diversity hypothesis that motivated the version was measured and **refuted**, and reported as such (L4.7). 150 tests pass. | Reviewed and accepted by A, 2026-11-27; L4.6 raised with R and re-measured in R's closing fixes | `docs/10`, `docs/11`, `scripts/run_final_test.py`, `scripts/report_figures.py`, `scripts/report_numbers.py`, `report/latex/week{3,4}_*.tex`, `ai_governance/AI_AUDIT.md` A-6 |
| 2026-11-27 | C | **Module 2 governance reproduction** — P-2 records a controlled AI exchange on statistical-test selection; A-2 documents why the initial fold-level permutation recommendation was not used. | Verified the fold windows and paired-bootstrap protocol against source/docs; recalculated the 1.87 percentage-point train-validation prevalence difference from documented rounded rates. No p-value, model comparison, or test-block access. | Reviewed by C, 2026-11-27 | `ai_governance/prompts/P-2_statistical-test-assumptions.md`, `ai_governance/AI_AUDIT.md` A-2 |
| 2026-11-27 | C | **Module 2 SOTA benchmark research** — AI-assisted discovery and synthesis of three credit-scoring/default papers for `docs/06`; values were taken from Lessmann et al. Table 4, Cui et al. Table 2, and Zhang et al. Table 2, not from model memory. | Opened the full text of all three papers; checked metrics, dataset descriptions, feature scope and split protocols against the corresponding sections/tables. The synthetic dataset in Zhang et al. is explicitly marked non-comparable; no literature AP range or test-block inference was invented. | Reviewed and accepted by C, 2026-11-27 | `docs/06_SOTA_BENCHMARKS.md`, `report/latex/references.bib`, `ai_governance/AI_AUDIT.md` A-7 |
| 2026-11-27 | C | **Module 2 learning/testing, baseline/calibration, and benchmark notebooks** — completed notebooks 2.3–2.5 using validation-plan documentation, synthetic guard fixtures, the saved Week 2 baseline record, and verified benchmark sources. | Executed all three notebooks end to end: 20 code cells completed with no errors or remaining TODOs. No project cohort was loaded, no model was refit, and no test-block observations were read or scored. | Reviewed and accepted by C, 2026-11-27 | `notebooks/step2_standard_solutions/2.3_learning_testing_plan.ipynb`, `2.4_baseline_and_calibration.ipynb`, `2.5_sota_benchmarks.ipynb` |
| 2026-11-27 | C | **Module 2 plan consistency corrections** — aligned regularisation selection and the Week-2 baseline budget in `docs/04` with the applied protocol. | Checked the four train-only folds, validation scoring, and fixed `C = 1` baseline against `docs/05` and `docs/07`; no test-block observations were accessed. | Reviewed and accepted by C, 2026-11-27 | `docs/04_LEARNING_TESTING_PLAN.md` |
| 2026-11-27 | C | **Module 2 milestone closure** — updated the Module 2 milestone status and only backlog items B03/B08 (plus their directly related status note). | Marked the completed milestone exit criteria, B03 and B08; verified against the delivered plan, benchmark sources, and executed notebooks. No project data was loaded or scored. | Reviewed and accepted by C, 2026-11-27 | `docs/MILESTONES.md`, `docs/09_BACKLOG.md` |
| 2026-11-27 | C | **Module 3 PR #25 review** — reviewed the merged `module-3-final-fixes` diff against its `main` base and drafted two review comments. | Source inspection found that the new notebook cells call a loader that reads the cohort and test-date metadata, and the report's uniform 30 × 4 budget claim contradicts its v0.3 no-search statement. No project data was loaded or scored; comments were not posted. | Reviewed and accepted by C, 2026-11-27 | `#25`, `src/automl/experiment.py`, `report/latex/main.tex`, notebooks 2.6 and 3.1–3.3 |
| 2026-11-27 | C | **Correction of Module 3 PR review findings** — updated the report, handoff, and Module 3 notebooks to describe the test boundary and search budget precisely. | Replaced absolute test-never-loaded wording with an explicit caveat that `load_experiment_data()` reads test dates for a temporal assertion while returning no test rows. Replaced the report-wide 30 × 4-every-family claim with the distinction between tuned v0.1/v0.2/v0.4 searches and v0.3, which runs no new search. JSON and whitespace checks pass; no test rows were scored. | Reviewed and accepted by C, 2026-11-27 | `report/latex/main.tex`, `docs/HANDOFF_M3_TO_M4.md`, `notebooks/step2_standard_solutions/2.6_automl_v0.1.ipynb`, `notebooks/step3_improved_automl/3.1_limitations_of_v0.1.ipynb`, `3.2_automl_v0.2_advanced.ipynb`, `3.3_automl_v0.3_ensemble.ipynb` |
| 2026-11-27 | A | **Signing pass on this log** — A directed the assistant to sign his pending disclosure rows; the assistant ran the checks behind the signature and edited only the review column of the six rows plus A's topic-coverage checkbox. No claim in any other column was altered. | The pinned `.venv` was used: 160 tests pass. For the one row covering work R added to `src/evaluation/` (module 4's own file), the specific claim was re-run rather than taken on trust — `tests/test_metrics.py::test_fast_resampled_ap_equals_sklearn` asserts equality with sklearn's average precision to 1e-12 with and without ties, and passes. Table integrity checked: 368 lines before and after, 7 rows changed, no column added or removed. A stale parenthetical in the brick-4 row ("to be reviewed by A") was updated so the row no longer contradicts its own review column. The test block was not read. | Reviewed and accepted by A, 2026-11-27 | `ai_governance/PROMPT_LOG.md` |
| 2026-11-29 | A | **Report front matter and English proofread** — the title and subtitle of `report/latex/main.tex`, the author line (`Group XX` replaced by **Group 1**, and the four names written in exactly as A supplied them: K. Oussama, S. Clément, Richard K., V. Adrian), a 192-word abstract, the removal of every `\todo{}` use and of the `\todo` macro and its comment, and an English pass over the whole file: a broken sentence on the snapshot's row counts (the `(1.68 GB)` fragment left stranded by an earlier insertion), `beside`→`alongside`, `cut three declared ways`→`cut in three declared ways`, `spanning a … to a transformer`→`spanning from a …`, a dangling participle in the group-leakage paragraph, a missing comma in a subfigure caption in the Results section, two raw `§` characters replaced by `\S`, and a self-referential `Section~\ref{sec:discussion}` repointed to a new `\label{sec:threats}` on *Threats to validity*. Then, once a TeX toolchain existed, three typesetting fixes found by actually compiling: the author block rebuilt without `\and`, which was making `Group 1` the first author column and dropping the fourth name onto a line of its own; `\_` redefined as `\textunderscore\allowbreak` so that long `\texttt` identifiers wrap instead of running up to 5 cm into the margin (every `\_` in the file sits inside a `\texttt`, so no character moves); and three `\allowbreak`s inside one long module path whose slashes were unbreakable. No number, claim, citation key, table or figure was changed, and no section other than the front matter was rewritten. | Every figure in the abstract was copied from the report body, not recomputed, and each was grepped back to its source there: 589,249 loans and 14.03 % from the cohort table, 0.2681 [0.2634, 0.2732] and the 0.1470 chance level from `tab:results`, and the paired gains +0.0152 [0.0109, 0.0195] over `int_rate` and +0.0373 [0.0335, 0.0414] over `grade` from the Results section. Group number 1 was read from `docs/00_PROJECT_CHARTER.md` §1, `README.md` and the three `ai_governance/` headers, which agree. The four names were supplied by A in session and written verbatim; no surname was expanded or inferred from a git identity, and the two the repository does record (C, R) are consistent with the initials given. A static check of the LaTeX reports no undefined reference (9 refs against 15 labels), no undefined citation (all 8 keys present in `references.bib`), balanced environments, braces and `$`, and zero remaining TODO markers; the abstract measures 192 words. The report **was compiled**: MiKTeX 25.12 installed per-user at A's direction, then `pdflatex` → `bibtex` → `pdflatex` ×2 (`latexmk` needs Perl, which is absent). The final run reports **0 errors, 0 undefined references, 0 undefined citations and no rerun requested**, 19 pages. Overfull boxes went from 8 (worst 151 pt ≈ 5.3 cm, inside the leakage table) to 4 (worst 24.7 pt ≈ 0.87 cm), each remaining one a `\texttt` identifier or a math list that only rewording could shorten; the 30 underfull boxes are inter-word stretch. `cm-super` was installed so the text embeds as 21 Type 1 outlines with **zero Type 3 bitmaps**. The title page and the leakage table were rendered to PNG and read back to confirm the author block and the identifier wrapping are right, and `pdftotext` confirms the broken path still reads `diagnostics.py::perturbation_test`. The PDF is copied to `report/Report_Group_1.pdf`; `check_compliance.py` drops from 4 warnings to 2, both substring false positives on the word TODO in prose. Richard's feature-selection result placeholder was already resolved on `main` and was left untouched. No experiment was run and the test block was not read. | Reviewed and accepted by A, 2026-11-29 | `report/latex/main.tex`, `report/Report_Group_1.pdf`, `ai_governance/PROMPT_LOG.md` |
