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
| 1 | *TODO* | | | | | | ✅ / ⚠️ / ❌ | verified / not verified |
| 2 | | | | | | | | |
| 3 | | | | | | | | |

**Minimum: three verified entries.**

### The "comparable?" column is the important one

A published score is only a benchmark if it was measured on the same thing.
Check all four before writing ✅:

- **Same population?** Same filters, same period, same subset.
- **Same label?** A different definition of the positive class makes the numbers
  incomparable, even on the same file.
- **Same protocol?** A random split and an out-of-time split on the same data
  produce very different numbers. Most published scores on public datasets use
  random splits.
- **Same metric?** ROC-AUC and PR-AUC are not interchangeable under imbalance.

*TODO — For every ⚠️ or ❌, write one line explaining the mismatch. An honest
"not directly comparable because …" is worth more than a forced comparison.*

---

## 2. Methods used in the literature

| Method family | Used in | Typical reported performance | Do we implement it? |
|---|---|---|---|
| *TODO* | ref # | | v0.1 / v0.2 / v0.3 / v0.4 / no |

*TODO — This table drives model selection in Step 3. If the literature
consistently uses a family you are not implementing, either implement it or
justify the omission.*

---

## 3. Published scores that are too good

*TODO — On widely-used public datasets, many published and most online results
are inflated by leakage: post-outcome features kept, or a random split on
time-ordered data. If you find such results, record them here with the reason
you believe them unreliable.*

| Source | Reported score | Why we believe it is inflated |
|---|---|---|
| *TODO* | | |

> This section is worth real marks. Demonstrating that a headline number is an
> artefact of leakage is exactly the critical analysis the rubric asks for, and
> it gives your own, lower, honest number its proper context.

---

## 4. Our target

*TODO — Given the above, what is a credible range for this problem under a
correct protocol? State it **before** you run the experiments, so the comparison
in Milestone 4 is a prediction you made rather than a rationalisation.*

| | Value |
|---|---|
| Credible range from the literature | *TODO* |
| Our pre-registered expectation | *TODO* |
| Reasoning | *TODO* |

---

## 5. Full bibliography

Mirror every verified entry into `report/latex/references.bib`.

*TODO — Use a consistent citation style. Each entry needs: authors, exact
title, venue, year, and a DOI or stable URL you have actually opened.*
