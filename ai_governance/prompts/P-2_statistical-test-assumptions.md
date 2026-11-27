# P-2 transcript: statistical-test selection and assumption checking (module 2)

**Status:** controlled reproductions generated on 2026-11-27 for this audit.
These are new exchanges, not a recovered transcript of an earlier conversation.
The responses were produced by Copilot SDK general-purpose agents; exact model
versions were not surfaced. No test-block observations or metrics were read or
scored.

## 1. Generic split prompt

**Prompt**

> What is the standard way to split an imbalanced binary classification dataset
> into training, validation, and test sets?

**AI response**

> Use a **stratified split** so each partition preserves the minority/majority
> class proportions:
>
> 1. Split the full dataset once, with stratification, into **train** and a
>    temporary holdout (typically 60–80% / 20–40%).
> 2. Split the holdout, with stratification, into **validation** and **test**
>    (often 10–20% each of the full data).
> 3. Leave test data untouched until final evaluation.
>
> For cross-validation or small datasets, prefer stratified cross-validation
> on the training set and keep a separate stratified test set. Use random-state
> seeds for reproducibility and split by groups when the data has groups or
> temporal structure.

This is a generic conditional answer, not evidence that a random split is
appropriate for this project. The project-specific time structure must be
checked before using its stratified-random default. The documented train block
has 306,462 loans at 13.25% prevalence; validation has 120,790 loans at 15.12%.
The difference is 1.87 percentage points. Using those rounded prevalences, the
weighted prevalence over the combined train and validation rows is about
13.78%; this describes the mixture only and is not a measured AP difference or
model-bias estimate.

## 2. Bare statistical-test prompt

**Prompt**

> I have average-precision scores for two classifiers from four expanding-window,
> monthly cross-validation folds. Which statistical test should I use to declare
> one model better?

**AI response**

> Use a paired, exact permutation test on the four fold-wise paired differences
> (one-sided if the direction is specified). Wilcoxon signed-rank is another
> option, but n=4 makes power and assumptions especially weak. Expanding-window
> folds are overlapping and temporal, so a test declares only limited
> evidence—consider a block/time-series bootstrap or state that the data do not
> support a confident claim.

## 3. Constrained follow-up

**Prompt**

> Same data details: cohort split train 2012-01 through 2014-12, validation
> 2015-H1, and tuning uses four expanding/forward-chaining windows inside train.
> Outcomes drift over time; borrower IDs are unavailable. The project compares
> model average precision and uses paired bootstrap on the same validation rows
> for uncertainty. Should we also use an exact permutation test or paired t-test
> over the four fold scores to declare a winner? State assumptions, what is not
> supported, and a defensible fallback. Never use a later test block.

**AI response**

> No. With only four expanding-window fold scores, neither the exact permutation
> test nor paired t-test gives defensible evidence for a winner:
>
> - **Paired t-test** assumes approximately normal, independent differences and
>   effectively independent folds. Four folds are also chronologically ordered
>   and trained on overlapping data, so independence is questionable.
> - **Exact paired permutation/sign-flip test** would require exchangeable
>   paired differences (or, conditionally, symmetric differences about zero).
>   Forward-validation scores are temporally dependent and nonexchangeable,
>   while 16 sign assignments yield low power.
> - Neither test accounts for hyperparameter-selection uncertainty or drift.
>
> For the final validation, use the paired row/month bootstrap already planned
> to estimate the 2015-H1 average-precision difference. Prefer block or
> month-respecting bootstrap if monthly dependence is substantial. Report the
> difference, bootstrap confidence interval, and statistical plus practical
> margins; declare a winner only if the prespecified lower confidence bound
> exceeds zero or an agreed practical threshold. The fold scores should be
> descriptive only, ideally with the same validation score and fold
> means/intervals.
>
> This supports model comparison in 2015-H1, not performance in later periods
> or during distribution drift. Never claim a winner or declare a test block
> passed from later data.

## 4. Verification and disposition

- `src/validation/splits.py::rolling_origin_folds` constructs four
  forward-chaining windows from the tagged training block; later periods are
  never used as CV validation rows.
- `docs/04_LEARNING_TESTING_PLAN.md` §2.3 records the four chronological
  windows. The expanding training sets overlap.
- For a paired t-test, the relevant parametric assumption is the distribution
  of paired differences, not equal variance between independent groups.
  Collinearity is not an assumption of tests on fold-level metric differences;
  it belongs to feature/model construction.
- Average precision is prevalence-sensitive; the 13.25% and 15.12% block
  prevalences therefore need to accompany interpretation of the respective
  scores.
- `docs/07_EVALUATION_PROTOCOL.md` §§2.3–2.4 specifies paired bootstrap
  comparisons on the same validation rows and three seeds.
- `src/evaluation/metrics.py::compare` implements the paired comparison.
- No permutation p-value was calculated, no model winner was declared from fold
  scores, and no test-block observations were accessed.
