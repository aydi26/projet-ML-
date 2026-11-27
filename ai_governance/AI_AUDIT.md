# AI_AUDIT — Catch & Correct Report

**Group 1 · ML-2026, ESILV**
Criterion 2 — **5 points**. Required: **≥ 4 substantive flaws, minimum 1 per student.**

---

## The rule that decides this criterion

> *"Claiming the AI made zero errors scores 0/5."*

Full credit:

> *"Catches ≥ 4 substantive flaws (preprocessing leakage, wrong imbalance
> metric, violated test assumptions) with root-cause analysis and verified fixes."*

Failing:

> *"Claims AI made zero mistakes; catches only typos; final pipeline contains
> undetected leakage or hallucinated APIs."*

**A typo is not a finding.** A finding changes a number, a conclusion, or the
validity of the protocol.

---

## Entry template

```markdown
### A-N — <short title>

- **Author:** <name>  ·  **Date:** YYYY-MM-DD  ·  **Module:** <1-4>
- **Severity:** critical (invalidates results) | major (changes numbers) | minor
- **Location:** `path/to/file.py:LINES` or notebook cell
- **Related prompt:** P-__

**What the AI produced**
```python
# the flawed snippet, verbatim
```

**Why it is wrong — root cause**
> Not "it was wrong" but *why the model produced it*: a pattern that is correct
> for i.i.d. data applied to time-ordered data, a library default that assumes
> balanced classes, an API that does not exist, …

**How we detected it**
> Code review / a failing test / an implausible metric / a manual check.

**Measured impact**
> before → after, with numbers. This is what distinguishes a real finding.

**Fix applied**
```python
# the corrected snippet
```

**Regression guard**
> `tests/test_*.py::<test_name>` — so it cannot come back.
```

---

## Where to look

These are **hypotheses to verify with your own measurements**, not findings to
copy. An entry you did not reproduce is a fabricated result.

| # | Flaw to look for | Typical origin |
|---|---|---|
| 1 | Transformer fitted before the train/test split | "preprocess then split" tutorials |
| 2 | Resampling applied outside the cross-validation fold | every SMOTE example online |
| 3 | Accuracy reported on an imbalanced target | `sklearn`'s default `score()` |
| 4 | Random split applied to time-ordered data | the default suggestion of every LLM |
| 5 | Features recorded after the outcome kept in the matrix | public notebooks on public datasets |
| 6 | Early stopping or threshold tuned on the test set | raises no error, invisible in review |
| 7 | Feature selection performed on the full dataset | "select features, then cross-validate" |
| 8 | Statistical test used without checking its assumptions | normality, equal variance, independence |
| 9 | Unequal hyperparameter budget between compared models | tuned new model vs default baseline |
| 10 | Hallucinated API — a function or argument that does not exist | confident invention |
| 11 | Fabricated reference or benchmark figure | confident invention |
| 12 | Survivorship / censoring bias in cohort construction | filtering on an outcome column |

> **The 10/20 cap.** Red-Flag Modifier 2 caps the technical grade at 10/20 for
> *"fitting scalers, imputers, or SMOTE prior to train/validation split
> **without fixing it in AI_AUDIT.md**"*. Catching and documenting it here is
> what protects the grade — so if it happened, write it up rather than quietly
> correcting it.

---

## Entries

### A-1 — **O** · Mixed ID types break cohort caching

- **Author:** O (drafted with AI assistance; reviewed and accepted by O on 2026-11-21) · **Date documented:** 2026-11-21 · **Module:** 1
- **Severity:** major (cohort construction failed before the cache could be written)
- **Location:** `src/data/cohort.py`, chunked CSV read
- **Related prompt:** P-5

**What the AI produced**
> The earlier cohort reader allowed pandas to infer the `id` dtype while reading chunks. The exact pre-fix source is not retained in Git history, so no verbatim flawed snippet is reproduced.

**Why it is wrong — root cause**
> A CSV chunk with numeric-looking IDs was inferred as integer, while a later chunk contained a string ID. The resulting mixed-type column could not be consistently converted to Parquet's integer type.

**How we detected it**
> O ran the cohort command and reported PyArrow's `ArrowInvalid`: it could not convert `'39310118'` from string to `int64` in column `id`.

**Measured impact**
> Before the fix, cohort construction failed during Parquet caching. After reading `id` as pandas string dtype, the synthetic regression case preserved the late string ID through the Parquet round-trip; the full cohort rebuild succeeded with 1,004,500 rows (the pre-window cohort of 2026-11-21; the same build now yields 589,249 rows after the maturity window added on 2026-11-25).

**Fix applied**
```python
pd.read_csv(
    _raw_path(),
    usecols=usecols,
    dtype={"id": "string"},
    chunksize=200_000,
    low_memory=False,
)
```

**Regression guard**
> `tests/test_cohort.py::test_build_cohort_caches_mixed_id_chunks_as_strings`

**Verification status**
> The test passed in the focused suite. Status: drafted with AI assistance; reviewed and accepted by O on 2026-11-21.

### A-2 — **C** · Fold-level permutation advice did not establish its assumptions

- **Author:** C (drafted with AI assistance; reviewed by C on 2026-11-27) · **Date:** 2026-11-27 · **Module:** 2
- **Severity:** moderate (could produce an unsupported inferential claim; no p-value or winner was reported)
- **Location:** `ai_governance/prompts/P-2_statistical-test-assumptions.md`; the affected decision is the fold-level comparison described in `docs/04_LEARNING_TESTING_PLAN.md` §2.3
- **Related prompt:** P-2

**What the AI produced**
> "Use a paired, exact permutation test on the four fold-wise paired differences (one-sided if the direction is specified). Wilcoxon signed-rank is another option, but n=4 makes power and assumptions especially weak. Expanding-window folds are overlapping and temporal, so a test declares only limited evidence—consider a block/time-series bootstrap or state that the data do not support a confident claim."

The answer did flag weak power and temporal overlap. The issue is that it
nevertheless led with an exact fold-level permutation test before establishing
the assumptions that would make its p-value interpretable.

**Why it is wrong — root cause**
> The four folds are chronological forward-chaining windows, not four exchangeable independent replications: their training sets expand and overlap, and the outcomes drift over time. An exact permutation/sign-flip test on their four scores would require exchangeability under the null (or an appropriate symmetry assumption); a paired t-test would additionally require defensible distributional and independence assumptions. Those assumptions were not established. The constrained follow-up rejected both tests as a winner-selection rule and kept the fold scores descriptive.

**How we detected it**
> Compared the recommendation with the actual fold construction in `src/validation/splits.py::rolling_origin_folds` and the four-window table in `docs/04_LEARNING_TESTING_PLAN.md` §2.3. The registered comparison procedure in `docs/07_EVALUATION_PROTOCOL.md` §§2.3–2.4 instead uses a paired bootstrap on the same validation rows and three seeds.

**Measured impact**
> No p-value was calculated and no model was selected from a fold-level significance test, so no reported score or model decision was changed. The documented train/validation prevalences are 13.25% and 15.12% (a 1.87 percentage-point difference); this confirms temporal distribution change but is not a measurement of permutation-test error or AP bias. The initial generic split response and the calculation are also preserved in the transcript; that response included a temporal-data caveat and is not reported as an outright false recommendation.

**Fix applied**
> The constrained response rejects the fold-level t-test and permutation test for declaring a winner. Fold scores remain descriptive. For validation model comparisons, follow the existing paired-bootstrap decision rule and report its scope: row resampling estimates validation sampling variability and does not itself account for temporal dependence or unobserved repeated borrowers. A month/block-respecting analysis would be needed if that dependence is material; no such result is claimed here.

**Regression guard**
> Protocol review: `docs/04_LEARNING_TESTING_PLAN.md` §2.3 and `docs/07_EVALUATION_PROTOCOL.md` §§2.3–2.4. `tests/test_splits.py` checks chronology and the frozen split boundaries; it does not automatically validate arbitrary statistical tests. No test-block data was accessed for this finding.

### A-3 — **R** · Fold scores over different windows made the ensemble look better

- **Author:** R (drafted with AI assistance from the session history; accepted by R on 2026-11-26) · **Date:** 2026-11-26 · **Module:** 3
- **Severity:** major (reverses a model comparison if read from the leaderboard)
- **Location:** `src/models/ensemble.py::forward_scores`, read through `src/automl/pipeline.py::leaderboard`
- **Related prompt:** P-3

**What the AI produced**
```python
# src/models/ensemble.py: window k is scored by a combiner fitted on windows < k,
# so stacking has no score for the first window
for k in np.unique(window):
    before, here = window < k, window == k
    combiner = build_combiner(combination)
    if combiner.needs_fit:
        if not before.any():
            continue                     # stacking: 3 fold scores, not 4
        combiner.fit(P[before], y[before])
```
The leaderboard then printed `cv_pr_auc`, the mean of those scores, beside the
4-fold mean of every single model, with nothing to show they covered different
windows.

**Why it is wrong — root cause**
> Skipping the first window is right: stacking cannot be scored there without
> fitting on it. The flaw is in the comparison. A mean over windows 2–4 was put
> next to means over windows 1–4, and window 1 (2013-H1, the shortest history)
> scores below the mean of windows 2–4 (LightGBM, seed 42: 0.2152 against 0.2264),
> so leaving it out raises the mean. (A first draft of this entry called window 1
> "the hardest"; it is not: 2013-H2 is the lowest window for every model and seed.
> Corrected 2026-11-27 from the recorded fold scores.) The pattern "compare CV means" is valid only when every model
> is scored on the same folds, an assumption the AI kept from the single-model
> case.

**How we detected it**
> Manual check of the v0.3 run: stacking ranked above LightGBM on the folds but
> below it on validation, which a fair comparison should not produce. Recomputing
> LightGBM on the same three windows explained the gap.

**Measured impact** (extended set, seed 42)

| | Stacking | LightGBM v0.2 | Reading |
|---|---|---|---|
| CV mean as printed | 0.2278 (3 windows) | 0.2236 (4 windows) | stacking "+0.0042" |
| CV mean, same 3 windows | 0.2278 | 0.2264 | stacking +0.0014 |
| Validation AP | 0.2613 | 0.2627 | stacking **−0.0014 [−0.0022, −0.0007]**, loses in 3/3 seeds |

> Read from the leaderboard, the fold scores would have declared the ensemble
> the better model; validation shows the opposite.

**Fix applied**
```python
# src/automl/pipeline.py::leaderboard: the fold count is printed next to every CV mean
            f"cv_{metric}": r["cv_mean"],
            "cv_std": r["cv_std"],
            "n_folds": r["n_folds"],
```
> and a protocol rule: fold means are compared on matched windows only, and the
> decision between versions reads validation (`docs/07_EVALUATION_PROTOCOL.md`
> change log, `docs/10_LIMITATIONS_LOG.md` L3.3).

**Regression guard**
> `tests/test_automl_pipeline.py::test_leaderboard_shows_how_many_folds_each_cv_mean_covers`

### A-4 — **A** · The AI-drafted architecture did not match the paper it cited

- **Author:** A (drafted with AI assistance; reviewed and accepted by A on 2026-11-27) · **Date:** 2026-11-27 · **Module:** 4
- **Severity:** major (the implementation and the card both misdescribed the cited reference)
- **Location:** `src/models/deep.py` (TransformerBlock, FTTransformer, the optimiser), `docs/11_ALGORITHM_CARD_DL.md` section 3.2
- **Related prompt:** P-4

**What the AI produced**

A clean FT-Transformer, and a card section describing it, both drafted from the
assistant's recollection of Gorishniy et al. rather than from the paper. The
feed-forward block was

```python
self.ffn = nn.Sequential(
    nn.Linear(d_token, d_ffn),
    nn.GELU(),
    nn.Dropout(ffn_dropout),
    nn.Linear(d_ffn, d_token),
)
```

every block normalised its attention input, and the optimiser decayed every
parameter:

```python
optimiser = torch.optim.AdamW(network.parameters(), lr=..., weight_decay=...)
```

**Why it is wrong — root cause**

Not a hallucination: a *plausible average*. GELU is the activation most
transformer implementations use, uniform pre-norm is the textbook pre-norm, and
decaying all parameters is the default call. Each is what the surrounding
literature does, which is exactly why it survives review by someone who also
knows the literature and not this paper. The brief grades fabricated references
as a major failure, and a correctly cited paper whose contents are quietly
wrong is the same failure wearing a citation.

The paper says otherwise in three places, quoted from arXiv:2106.11959v5:

- "In the PreNorm setting, we also found it to be **necessary to remove the
  first normalization from the first Transformer layer** to achieve good
  performance."
- "Throughout the whole paper we used the **ReGLU** activation, since it is
  reported to be superior to the usually used GELU activation ... However, we
  did not observe strong difference between ReGLU and ReLU in preliminary
  experiments."
- Table 12: weight decay "0.0 for Feature Tokenizer, LayerNorm and biases".

**How we detected it**

By refusing to write section 2 of the algorithm card from memory. The PDF was
downloaded and its text extracted, and each architectural claim in the drafted
section 3.2 was checked against a quotation. Nothing else would have caught it:
the code ran, the tests passed, and the model learned.

**Measured impact**

Same smoke both sides — 60,000 training rows, 8 epochs, `d_token` 64, 2 blocks,
seed 42:

| | Validation average precision |
|---|---:|
| As drafted (GELU, uniform pre-norm, uniform decay) | 0.2501 |
| As the paper specifies | **0.2486** |

**The corrected version scores slightly lower**, and the two runs stopped at
different epochs (3 and 2), so they are not perfectly matched. The honest
reading is that the difference is noise at this sample size.

That is the finding worth recording. The impact of this class of error is not
that the number moves; it is that the report would have cited a paper for an
architecture it did not implement, and the defense question "why ReGLU?" would
have had no answer. We kept the corrected version precisely because the
justification is fidelity, not performance — reporting it the other way round
was available and would have been a lie.

**Fix applied**

```python
# first=(i == 0) for the block list
self.norm_attention = nn.Identity() if first else nn.LayerNorm(d_token)

self.ffn = nn.Sequential(
    nn.Linear(d_token, 2 * d_ffn),   # ReGLU consumes half its input
    ReGLU(),
    nn.Dropout(ffn_dropout),
    nn.Linear(d_ffn, d_token),
)

decayed, undecayed = [], []
for name, parameter in network.named_parameters():
    exempt = name.startswith("tokenizer.") or "norm" in name or name.endswith(".bias")
    (undecayed if exempt else decayed).append(parameter)
```

**Regression guard**

`tests/test_deep.py::test_the_first_block_drops_the_attention_normalisation`,
`::test_the_feed_forward_uses_the_paper_s_gated_activation`, and
`::test_normalisation_gains_and_biases_escape_weight_decay`. The first asserts
`Identity` on block 0 and `LayerNorm` on every later block, so the convenient
uniform version cannot come back unnoticed.

### A-5 — **O** · Unverified Lending Club fields passed feature selection

- **Author:** O (drafted with AI assistance; reviewed and accepted by O on 2026-11-21) · **Date:** 2026-11-21 · **Module:** 1
- **Severity:** major (the selector contradicted the documented point-in-time rule)
- **Location:** `src/features/engineering.py`, `select_feature_columns`
- **Related prompt:** P-1

**What the AI produced**
```python
excluded = set(META_COLUMNS) | {"earliest_cr_line", "emp_length", "title", "desc", "zip_code"}
if not include_grey_zone:
    excluded |= set(GREY_ZONE_COLUMNS)

for col in df.columns:
    if col in excluded:
        continue
    if pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
        numeric_cols.append(col)
```

**Why it is wrong — root cause**
> A denylist silently treated every numeric or low-cardinality field not explicitly excluded as safe. That contradicted the data dictionary's rule that timing-unverified candidates must be held out.

**How we detected it**
> A 1,000-row sample from the local raw CSV was read, the configured leakage columns were removed as in cohort construction, and the previous selector was run after row-wise engineering. The selected names were compared with the `Unverified` rows in the data dictionary.

**Measured impact**
> Before the fix, the selector returned 105 features, including 77 raw fields marked Unverified. After the fix, the default set contained 6 features (5 source fields plus `fico_mean`) and none of the unverified fields; an explicit grey-zone sensitivity option returned 11.

**Fix applied**
```python
allowed_lending_club = set(ORIGINATION_COLUMNS)
allowed_derived = {"fico_mean"}
if include_grey_zone:
    allowed_lending_club |= set(GREY_ZONE_COLUMNS)
    allowed_derived.add("installment_to_monthly_inc")
```
The selector now applies this allowlist only to the Lending Club schema; generic fixture frames retain their existing selection behavior.

**Regression guard**
> `tests/test_preprocessing.py::test_lending_club_features_require_timing_review`

**Verification status**
> The focused preprocessing tests pass. The timing allowlist is evidence-based. Status: drafted with AI assistance; reviewed and accepted by O on 2026-11-21.

---

### A-6 — **A** · A cited paper's claim was stated as our finding, in the wrong direction

- **Author:** A (drafted with AI assistance; reviewed and accepted by A on 2026-11-27) · **Date:** 2026-11-27 · **Module:** 4
- **Severity:** major (a written finding contradicted by this project's own measurement)
- **Location:** `docs/11_ALGORITHM_CARD_DL.md` section 6.3, notebook `3.4_automl_v0.4_deep_learning.ipynb` section 4
- **Related prompt:** P-4

**What the AI produced**

Not code — prose, drafted as the calibration section before the calibration was
measured:

> "Neural networks are systematically over-confident (Guo et al., ICML 2017), so
> the correction is expected rather than optional."

**Why it is wrong — root cause**

The citation is real and the claim is a fair summary of it. The failure is that
it was written as though it described *our* model. It did not: v0.4's mean
predicted probability is **0.1203** against **0.1512** observed — it is
**under**-confident, the opposite direction. The root cause is a reference used
as a substitute for a measurement. It is the same failure as A-4 one level up:
A-4 wrote an architecture from recollection of a paper, A-6 wrote a *result*
from recollection of a paper.

Worse, the sentence would have been *locally* defensible — v0.4 really is the
worst-calibrated of the three models (ECE 0.0309 against ~0.012) — so the
paragraph would have read as confirmed by the data while getting the mechanism
backwards.

**How we detected it**

By measuring before writing the number in, and by scoring the *other two* models
on the same rows. v0.4 alone cannot distinguish "neural networks are
miscalibrated" from "every model here is miscalibrated": LightGBM (0.1402) and
logreg (0.1403) under-predict too. The shared part is the training block's
13.25 % default rate against validation's 15.12 % — the prevalence shift of
L1.2 — not the architecture.

**Measured impact**

The claim as drafted: over-confidence, attributed to the architecture, citing
Guo et al. The claim as measured: under-confidence of 0.0309 ECE, of which the
part shared with two non-neural models is a prevalence shift and only the excess
over their ~0.012 is architectural. A second error was caught in the same pass:
the first draft fitted the calibrator on validation and scored ECE on
validation. Cross-fitting over 5 stratified folds is what the numbers now
report, because a map scored on the rows that fitted it measures nothing.

**Fix applied**

Section 6.3 now reports the measurement, names which half of the citation held,
and attributes the shared component to L1.2 rather than to the architecture. It
also records the consequence for the project's own default: isotonic reaches
~0.000 ECE but costs 0.0022–0.0029 AP through its ties, so
`src/evaluation/calibration.py` stays on strictly-monotone sigmoid, which cannot
reorder a ranking.

**Regression guard**

> `tests/test_metrics.py` already pins the property the section turns on — that
> a strictly monotone calibrator leaves a ranking metric unchanged while
> isotonic can move it. The prose failure has no unit test; the guard is the
> habit the entry records, that a claim about this data must come from this
> data.

**Verification status**
> The full suite passes (150 tests). The numbers in section 6.3 are reproduced by
> notebook 3.4 section 4, which computes them from the recorded predictions.
> Status: drafted with AI assistance; measured, corrected and accepted by A on 2026-11-27.

---

### A-7 — **C** · Synthetic loan benchmark was not comparable to real Lending Club

- **Author:** C (drafted with AI assistance; reviewed by C on 2026-11-27) · **Date:** 2026-11-27 · **Module:** 2
- **Severity:** minor (would change the interpretation, not our measured results)
- **Location:** `docs/06_SOTA_BENCHMARKS.md`, benchmark #3
- **Related prompt:** PROMPT_LOG disclosure row, “Module 2 SOTA benchmark research”

**What the AI produced**

AI-assisted source discovery surfaced Zhang et al. (2025) and the abstract's
XGBoost ROC-AUC of 0.9714 as a possible loan-default benchmark.

**Why it needed qualification — root cause**

The abstract reports the score but does not make the dataset's synthetic
construction prominent. A high score on a loan-default-labelled dataset is not
evidence of performance on observed Lending Club loans. A stratified random
split also does not test temporal generalization. Neither fact, on its own,
proves target leakage.

**How we detected it**

The full publisher PDF was opened and checked. Its data section describes a
synthetic dataset inspired by a Kaggle credit-risk dataset and synthetic-row
generation with SMOTENC; Table 2 reports the 0.9714 ROC-AUC.

**Measured impact**

The score itself was verified and unchanged. Its status changed from an
unqualified candidate to **not comparable**; it is not used to set a numeric
performance range or to predict our result.

**Fix applied**

`docs/06_SOTA_BENCHMARKS.md` identifies the synthetic data and random holdout,
marks the result non-comparable, and states that the paper does not establish
target leakage. No project rows were loaded or scored, and no final-test metric
was used for this benchmark analysis.

**Regression guard**

> The benchmark table requires the dataset, split protocol, metric and source
> table alongside every number; a source is not classified as comparable from
> its abstract or headline score alone.

**Verification status**
> Full-text dataset details and Table 2 were checked against the publisher PDF.
> Drafted with AI assistance; reviewed and accepted by C on 2026-11-27.

---

## Summary table

Fill this in as entries are added; it is what a grader reads first.

| ID | Title | Author | Severity | Impact (before → after) | Guard |
|---|---|---|---|---|---|
| A-1 | Mixed ID types break Parquet cohort caching | O | major | cohort build fails -> mixed ID string round-trips; full cohort rebuild succeeds | `test_build_cohort_caches_mixed_id_chunks_as_strings` |
| A-5 | Unverified features passed the Lending Club selector | O | major | 105 selected, 77 unverified -> 6 default, 0 unverified | `test_lending_club_features_require_timing_review` |
| A-2 | Fold-level permutation advice did not establish its assumptions | C | moderate | Exact permutation suggested for four chronological folds -> rejected after assumption review; no p-value or winner reported | `docs/04` §2.3, `docs/07` §§2.3–2.4; `tests/test_splits.py` checks chronology only |
| A-3 | Fold scores over different windows made the ensemble look better | R | major | stacking +0.0042 on folds as printed (3 vs 4 windows) -> +0.0014 on matched windows; validation -0.0014 [-0.0022, -0.0007] | `test_leaderboard_shows_how_many_folds_each_cv_mean_covers` |
| A-4 | AI-drafted architecture departed from the paper it cites | A | major | GELU instead of ReGLU, uniform pre-norm instead of the paper's first-layer removal, weight decay on every parameter -> all three corrected; 0.2501 -> 0.2486, i.e. noise, and kept for fidelity rather than for score | `test_the_first_block_drops_the_attention_normalisation` |
| A-6 | A cited paper's claim was written as our finding, in the wrong direction | A | major | drafted "neural networks are systematically over-confident (Guo et al.)" -> measured under-confidence (mean predicted 0.1203 vs 0.1512 observed), shared with LightGBM and logreg, so attributable to the L1.2 prevalence shift and not the architecture; calibrators also moved from in-sample to 5-fold cross-fitted | `tests/test_metrics.py` (monotone vs isotonic effect on ranking) |
| A-7 | Synthetic loan-default result was not comparable to real Lending Club | C | minor | XGBoost ROC-AUC 0.9714 verified in Table 2 -> retained only with synthetic-data and random-split caveats; not used as an OOT expectation | Full-text dataset description and Table 2; `docs/06` benchmark #3 |

---

## Honesty note

If one of the hypotheses above does **not** reproduce in your runs, document
what you observed instead. A documented non-reproduction is a genuine audit
finding. A copied finding you never measured is a fabricated result, which the
brief grades as a major methodological failure — the same category as the flaw
you were pretending to catch.
