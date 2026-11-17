# 07 — Evaluation Protocol

> **Milestone 3 · Owner: Module 3**
> Covers *Step 2.5 — "define your evaluation protocol"* and
> *Step 3.4 — "Analyze and critique your results using an evaluation protocol"*.
> Feeds the report section **Results → Metrics**.

This document is the contract that makes model comparisons meaningful. Fix it
before running experiments; every model in `src/automl/` is measured by it.

---

## 1. Metric selection

### 1.1 Primary metric

| Field | Value |
|---|---|
| Metric | *TODO* |
| Why it fits the business case | *TODO — reference doc 00 §2.2* |
| Value for a random model | *TODO* |
| Value for a perfect model | *TODO* |
| Sensitive to class prevalence? | *TODO* |

*TODO — Justify against the alternatives you rejected. Under imbalance,
accuracy rewards predicting the majority; ROC-AUC is insensitive to prevalence
and stays flattering; PR-AUC has a floor equal to the positive rate, so the
improvement over chance is directly readable. Pick, and say why.*

### 1.2 Secondary metrics

| Metric | What it adds | Why it is not primary |
|---|---|---|
| *TODO* | | |

### 1.3 Calibration metrics

*TODO — If the business case needs probabilities rather than a ranking,
calibration is not optional. Brier score, ECE, reliability diagram. Note which
calibration methods preserve the ranking (and therefore leave AUC unchanged).*

---

## 2. Comparison rules

These are the rules that make the Milestone 4 table defensible.

### 2.1 Equal budget

**Every model family gets the same hyperparameter-search budget.**

| Family | Budget (trials) | Search method | Search space size |
|---|---|---|---|
| Baseline | *TODO* | | |
| v0.2 advanced | *TODO* | | |
| v0.3 ensemble | *TODO* | | |
| v0.4 out-of-course | *TODO* | | |

> Comparing a tuned new model against an untuned baseline is the most common way
> to manufacture a fake improvement. If budgets differ for a practical reason,
> say so explicitly and treat the comparison as indicative only.

### 2.2 Identical everything else

| Held constant | Value |
|---|---|
| Splits | *TODO* |
| Feature set | *TODO* |
| Label definition | *TODO* |
| Metric computation code | *TODO — one shared function, not reimplemented per model* |

### 2.3 Uncertainty

| Field | Value |
|---|---|
| Method | *TODO — bootstrap over test rows, repeated seeds, or both* |
| Resamples / seeds | *TODO* |
| Interval reported | *TODO — e.g. 95 % percentile* |

*TODO — Repeated seeds measure training variance; bootstrapping the test set
measures sampling variance. They answer different questions. Say which you are
reporting, or report both.*

### 2.4 Decision rule

**Model A is declared better than model B when:** *TODO*

*TODO — Write this as a falsifiable rule, e.g. "the 95 % interval on the
difference excludes zero". Without it, the comparison becomes a reading of the
third decimal, and overlapping intervals get reported as a win.*

---

## 3. Experiment tracking

Every run writes a record so that any number in the report can be traced back.

| Field | Where |
|---|---|
| Configuration | `experiments/configs/<run_id>.yaml` (committed) |
| Metrics | `experiments/results/<run_id>.json` (gitignored) |
| Seed | in the config |
| Git commit of the code | in the config |

*TODO — Define the `run_id` convention, e.g. `v0_2__lgbm__seed42__20261124`.*

---

## 4. Diagnostics run for every model

| Diagnostic | Purpose | Output |
|---|---|---|
| Train vs validation gap | overfitting / underfitting | table |
| Learning curve | is more data the bottleneck? | figure |
| Validation curve | is capacity the bottleneck? | figure |
| Reliability diagram | calibration | figure |
| Confusion matrix at the chosen threshold | operating point | table |
| Per-slice performance | failure modes | table |
| Residual / error analysis | what is systematically missed | prose |

*TODO — Tick which ones you actually produce. The rubric asks you to "analyze
and critique", which needs more than one aggregate number per model.*

---

## 5. Failure-mode analysis

*TODO — For each model: which slices does it fail on, and is the failure the
same across models? A failure shared by every model is a data or problem
limitation; a failure specific to one model is a model limitation. The
distinction is the critical analysis the rubric rewards.*

| Slice | Baseline | v0.2 | v0.3 | v0.4 | Reading |
|---|---|---|---|---|---|
| *TODO* | | | | | |

---

## 6. What would change our conclusion

*TODO — Name the observation that would make you abandon your main claim.
A conclusion that no evidence could overturn is not a scientific conclusion,
and this is a likely "what-if" question at the defense.*
