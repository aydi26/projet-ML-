# 06 — State-of-the-Art Benchmarks

> **Milestone 2 · Owner: Module 2**
> Covers *Step 2.4 — "Identify your benchmark models and their performance from
> the state-of-the-art"*.
> Feeds the report section **Scientific papers, references, external sources**.
> Notebook: `notebooks/step2_standard_solutions/2.5_sota_benchmarks.ipynb`.

---

## ⚠️ Read before adding a single row

The brief grades **fabricated references as a major methodological failure**,
and LLMs invent plausible citations with complete confidence — correct-looking
authors, a real venue, a realistic score, and a DOI that resolves to nothing.

Rules for this file:

1. **Open the paper.** Not the abstract, not a blog summary, not an LLM's recall.
2. **Copy the number from the paper's own table**, and record which table.
3. If you cannot access the paper, write *"not verified"* in the status column
   and do not cite it in the report.
4. Never paste a figure an assistant gave you from memory. If an AI suggested a
   reference, that interaction belongs in `PROMPT_LOG.md`, and the verification
   you performed belongs in `AI_AUDIT.md`.

---

## 1. Benchmark table

| # | Reference (authors, year, venue) | Dataset / subset | Protocol | Metric | Reported value | Table in paper | Comparable to ours? | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | Lessmann et al. (2015), *European Journal of Operational Research*, 247(1), 124–136 ([DOI](https://doi.org/10.1016/j.ejor.2015.05.030)) | Eight retail credit-scoring datasets; 12–37 input variables per dataset (Table 3) | Repeated random \(N\times2\)-fold CV; dataset-specific \(N\); internal five-fold CV for model selection | Mean rank by ROC-AUC across datasets; lower rank is better | ANN 16.2; logistic regression 20.1, among 41 classifiers | Table 4 | ⚠️ Different retail populations and labels; random folds, and ranks are not AP scores | Verified from full text |
| 2 | Cui et al. (2022), *BCP Business & Management*, 23, 894–902 ([DOI](https://doi.org/10.54691/bcpbm.v23i.1470)) | Kaggle Lending Club, 396,030 loans from 2007–2016; 27 raw variables including the target. Feature engineering prunes correlated fields, drops address/grade/subgrade, and adds credit length; no point-in-time audit is reported. | Stratified shuffle train/test evaluation, with and without SMOTE; exact split ratio and temporal cut are not stated | ROC-AUC, F2, accuracy | ANN without oversampling: ROC-AUC 0.7034, F2 0.5484 | Table 2 | ⚠️ Same platform, but different cohort, filters and horizon; random split and no AP | Verified from full text |
| 3 | Zhang et al. (2025), *Systems*, 13(7), 581 ([DOI](https://doi.org/10.3390/systems13070581)) | Synthetic loan-default data inspired by Kaggle; inputs include age, income, home ownership, loan amount/intent/rate, credit score, prior defaults and debt-to-income, with engineered features; SMOTENC generates additional synthetic rows | 80/20 stratified train/test; RFECV and model-based feature selection | ROC-AUC; F1 | XGBoost ROC-AUC 0.9714; Gradient Boosting F1 0.8084 | Table 2 | ❌ Synthetic population, random split and no AP; not a real-loan out-of-time result | Verified from full text |

The three rows are verified against the papers' full text, not just abstracts.

### The "comparable?" column is the important one

None is directly comparable to our out-of-time average-precision result:

- **#1:** the datasets are external retail credit portfolios, not our Lending
  Club cohort; the paper reports average ranks for ROC-AUC, not AP, and uses
  random repeated folds.
- **#2:** it uses Lending Club data but a different 2007–2016 Kaggle cohort and
  does not specify the same loan filters, outcome horizon, or temporal holdout.
  Its reported measures are ROC-AUC/F2/accuracy, not AP.
- **#3:** the paper explicitly uses synthetic data rather than observed Lending
  Club loans. Its stratified random holdout and ROC-AUC/F1 do not match our
  population, time protocol, or primary metric.

These are contextual results for related credit-default problems, not scores
to compare numerically with our out-of-time AP.

---

## 2. Methods used in the literature

| Method family | Used in | Typical reported performance | Do we implement it? |
|---|---|---|---|
| Logistic regression | #1 | Mean ROC-AUC rank 20.1 across eight datasets (Table 4; lower is better) | Yes: fixed baseline in v0.1; tuned in later comparisons |
| Artificial neural network | #1, #2 | Mean ROC-AUC rank 16.2 in #1; ROC-AUC 0.7034 and F2 0.5484 in #2 | No conventional ANN; v0.4's Transformer is a different architecture |
| Random forest | #1–#3 | #2: ROC-AUC 0.5875 without SMOTE and 0.6145 with SMOTE (Table 2) | Yes: v0.2 |
| Boosted trees | #3 | XGBoost ROC-AUC 0.9714; Gradient Boosting F1 0.8084 (Table 2, synthetic data) | Partly: LightGBM in v0.2; not XGBoost or scikit-learn Gradient Boosting |

The values above are individual results from different datasets and protocols,
not a pooled or expected performance range. The verified sources do not
establish that a single unimplemented family is necessary under our protocol.

---

## 3. High published scores and leakage evidence

No opened source provides enough evidence to label one of its reported scores
as target-leakage-inflated. A random split is a protocol mismatch for our
time-ordered cohort, but by itself does not prove leakage. The following
headline is therefore flagged as non-comparable, not as proven leakage:

| Source | Reported score | Interpretation and leakage evidence |
|---|---|---|
| Zhang et al. (2025), Table 2 | XGBoost ROC-AUC 0.9714 | The paper describes a synthetic dataset and synthetic-row generation; the random holdout estimates performance within that constructed dataset, not on independent real loans. This is a comparability limitation, not evidence of target leakage. |

> This section is worth real marks. Demonstrating that a headline number is an
> artefact of leakage is exactly the critical analysis the rubric asks for, and
> it gives your own, lower, honest number its proper context.

---

## 4. Our target

The verified papers report ROC-AUC ranks, ROC-AUC, F2, or F1 on different
populations and protocols. They do not support a numeric AP range for our
out-of-time Lending Club evaluation.

| | Value |
|---|---|
| Credible range from the literature | Not estimable for our AP protocol from these sources; no numeric conversion from ROC-AUC, F1, F2, or average rank is justified. |
| Our pre-registered expectation | No numerical performance range was recorded before the baseline experiment. The pre-registered decision criterion is an improvement of at least 0.02 PR-AUC on rolling validation when assessing a substantially weaker baseline (docs/04, §4); this is a decision threshold, not a test-score prediction. |
| Reasoning | Average precision depends on the scored block's prevalence (docs/07, §2). The literature uses different labels, populations, metrics and mostly random splits. We therefore do not retrofit a numeric range from the observed validation baseline or infer one from the reserved test block. |

---

## 5. Full bibliography

The following verified entries are also in `report/latex/references.bib`.

- Lessmann, S., Baesens, B., Seow, H.-V., and Thomas, L. C. (2015).
  “Benchmarking state-of-the-art classification algorithms for credit scoring:
  An update of research.” *European Journal of Operational Research*, 247(1),
  124–136. https://doi.org/10.1016/j.ejor.2015.05.030
- Cui, X., Huang, Y., Lai, S., Keong, C. I., and Wu, D. (2022). “Machine
  Learning on Credit Risk for Lending Club Business.” *BCP Business &
  Management*, 23, 894–902. https://doi.org/10.54691/bcpbm.v23i.1470
- Zhang, X., Zhang, T., Hou, L., Liu, X., Guo, Z., Tian, Y., and Liu, Y.
  (2025). “Data-Driven Loan Default Prediction: A Machine Learning Approach
  for Enhancing Business Process Management.” *Systems*, 13(7), 581.
  https://doi.org/10.3390/systems13070581
