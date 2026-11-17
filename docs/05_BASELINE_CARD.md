# 05 — Baseline Card

> **Milestone 2 · Owner: Module 2**
> Covers *Step 2.3 — "Implement your baseline solution, justify the model
> calibration"*.
> Feeds the report sections **Presentation of your models** and
> **Evaluation, comparison with the baseline**.
> Notebook: `notebooks/step2_standard_solutions/2.4_baseline_and_calibration.ipynb`.

Every later model is judged against the numbers on this card. If the baseline is
weak because it was built carelessly, every improvement you report afterwards is
inflated — and a grader who notices will discount the whole comparison.

---

## 1. The trivial baselines

Before the real baseline, record what costs nothing to beat. If a model does not
clear these, it has learned nothing.

| Baseline | Rule | Primary metric | Notes |
|---|---|---|---|
| Majority class | always predict the majority | *TODO* | shows why accuracy is useless under imbalance |
| Stratified random | predict at the base rate | *TODO* | the PR-AUC floor |
| Single best feature | threshold on one variable | *TODO* | the real bar to clear |

---

## 2. The reference baseline

| Field | Value |
|---|---|
| Model | *TODO* |
| Why this model | *TODO — interpretable, fast, well-understood failure modes, standard in the domain* |
| Features used | *TODO* |
| Preprocessing applied | *TODO — reference doc 03* |
| Hyperparameters | *TODO — every one, with its value* |
| Random seed | *TODO* |
| Training time | *TODO* |

### 2.1 Hyperparameter justification
*TODO — One line per hyperparameter. "Default" is an acceptable answer only if
you say so explicitly and know what the default is.*

---

## 3. Model calibration

> *Step 2.3 asks you to "justify the model calibration". This is the part teams
> skip, and it is worth asking about at the oral.*

**Calibration is not accuracy.** A model is calibrated when, among the cases it
assigns probability *p*, a fraction *p* really are positive. A model can rank
perfectly (high AUC) and still be badly calibrated — and if your business case
in doc 00 §2.2 needs a probability rather than a ranking, calibration is the
property that matters.

| Field | Value |
|---|---|
| Is a calibrated probability required by the business case? | *TODO — yes/no, with the reason from doc 00* |
| Calibration measured by | *TODO — Brier score, ECE, reliability diagram* |
| Observed calibration | *TODO* |
| Calibration method applied | *TODO — none / Platt / isotonic / temperature* |
| Fitted on | *TODO — must be the validation set, never the test set* |
| Effect on the ranking metric | *TODO — monotone methods leave AUC unchanged; say so and show it* |

### 3.1 Reliability diagram
*TODO — Figure `calibration_baseline.png`. Describe where the model is
over- or under-confident, not just that it is.*

### 3.2 Decision threshold
*TODO — The threshold is a business decision, not a default of 0.5. Derive it
from the error costs in doc 00 §2.2, and select it on validation.*

---

## 4. Baseline results

| Metric | Train | Validation | Test (once, at the end) |
|---|---|---|---|
| Primary | *TODO* | | |
| Secondary | | | |
| Calibration (Brier / ECE) | | | |

**Train-validation gap:** *TODO — and your reading of it: overfitting,
underfitting, or healthy?*

**Uncertainty:** *TODO — confidence interval on the primary metric. A point
estimate alone is what the rubric calls a "purely descriptive metric table".*

---

## 5. Error analysis

*TODO — Where does the baseline fail? Slice the validation set by the
dimensions that matter in your domain and report performance per slice. The
slices that fail here define what v0.2 and v0.3 need to improve, and they feed
`docs/10_LIMITATIONS_LOG.md`.*

| Slice | n | Metric | Comment |
|---|---|---|---|
| *TODO* | | | |

---

## 6. Reproduction

```bash
# TODO: the exact command that regenerates every number on this card
```

*TODO — Confirm the numbers reproduce from a clean clone. "It works on my
machine" is worth 0 of the 3 reproducibility points.*
