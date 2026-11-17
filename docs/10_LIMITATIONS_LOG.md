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

**Released:** *TODO* **Owner:** M3 **Config:** *TODO*

Scope per the guidelines: data preparation, feature engineering, model selection
across standard algorithms, hyperparameter optimisation.

### Contents
| Stage | Implementation |
|---|---|
| Data preparation | *TODO* |
| Feature engineering | *TODO* |
| Model selection | *TODO — the standard algorithms compared* |
| Hyperparameter optimisation | *TODO — method and budget* |

### Measured performance
| Metric | Baseline | v0.1 | Δ [95 % CI] |
|---|---|---|---|
| *TODO* | | | |

### Limitations identified
| # | Limitation | Evidence | Severity | Addressed in |
|---|---|---|---|---|
| L1.1 | *TODO* | | | v0.2 |
| L1.2 | *TODO* | | | v0.3 |

*Prompts to find real limitations rather than generic ones:*
- Which **slice** does it fail on? (doc 07 §5)
- Is it **under**-fitting or **over**-fitting? What is the gap?
- Which preprocessing choice is the bottleneck?
- Was the search budget exhausted, or did it stop improving?
- Is the probability output **calibrated**?

---

## Version 0.2 — Advanced algorithms

**Released:** *TODO* **Owner:** M3

Covers *Step 3.2 — "Implement advanced versions of the algorithms seen in class"*.

### Limitation of v0.1 that motivated this version
*TODO — cite L1.x explicitly.*

### What changed
*TODO*

### Measured performance
| Metric | v0.1 | v0.2 | Δ [95 % CI] |
|---|---|---|---|

### Limitations identified
| # | Limitation | Evidence | Severity | Addressed in |
|---|---|---|---|---|
| L2.1 | *TODO* | | | v0.3 |

---

## Version 0.3 — Ensemble

**Released:** *TODO* **Owner:** M3

Covers *Step 3.5 — "Combine several algorithms for ensemble learning decision
making"*.

### Limitation of v0.2 that motivated this version
*TODO*

### Ensemble design
| Field | Value |
|---|---|
| Base learners | *TODO* |
| Combination rule | *TODO — voting / averaging / stacking* |
| How meta-features are produced | *TODO* |
| Why the base learners are diverse | *TODO — an ensemble of near-identical models adds nothing* |

> ⚠️ If you stack, the meta-features must come from predictions the base learners
> did not train on. With a time axis, be careful: a cross-validation scheme that
> is not a partition of the data cannot be used by every stacking implementation.

### Measured performance
| Metric | v0.2 | v0.3 | Δ [95 % CI] |
|---|---|---|---|

### Limitations identified
| # | Limitation | Evidence | Severity | Addressed in |
|---|---|---|---|---|
| L3.1 | *TODO* | | | v0.4 |

---

## Version 0.4 — Out-of-course algorithm

**Released:** *TODO* **Owner:** M4

Covers *Step 3.6–3.8*. Algorithm description and paper justification:
`docs/11_ALGORITHM_CARD_DL.md`.

> ⚠️ **Step 3.5 (ensemble) and Step 3.6 (out-of-course algorithm) are two
> separate requirements.** One deliverable cannot satisfy both. If v0.3 is your
> ensemble, v0.4 must be something genuinely outside the course syllabus.

### Limitation of v0.3 that motivated this version
*TODO*

### Measured performance
| Metric | Baseline | v0.3 | v0.4 | Δ vs baseline [95 % CI] |
|---|---|---|---|---|

### Limitations identified
| # | Limitation | Evidence | Severity |
|---|---|---|---|
| L4.1 | *TODO* | | |

---

## Cross-version summary

| Version | Headline change | Primary metric | Δ vs baseline | Verdict |
|---|---|---|---|---|
| Baseline | — | *TODO* | — | reference |
| v0.1 | | | | |
| v0.2 | | | | |
| v0.3 | | | | |
| v0.4 | | | | |

### If a version did not improve anything

*TODO — Say so. A version that fails to beat its predecessor is a legitimate
result when the comparison is fair and the reason is analysed. The rubric asks
you to "analyze and critique your results"; manufacturing an improvement by
under-tuning the previous version is the failure mode it is guarding against.*
