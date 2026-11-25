# CHANGELOG — AutoML Pipeline Versions

The guidelines version the pipeline deliberately (*"Version 0.2, 0.3, 0.4,…"*).
This file is the public summary; the detailed analysis of what each version
fixed, and what it did not, lives in `docs/10_LIMITATIONS_LOG.md`.

**Rule: no new version without a documented limitation of the previous one.**

---

## [Unreleased] — scaffolding

- Repository structure, documentation templates, notebook outlines
- Baseline (logistic regression + calibration) implemented in `src/models/baseline.py` and fitted on the corrected split by `scripts/run_baseline.py` (seed 42): validation average precision 0.2095 [0.2055, 0.2139] against a 0.1512 chance level, ROC-AUC 0.6230, Brier 0.1257, ECE 0.0166. It loses to Lending Club's own grade (0.2309) by -0.0214 [-0.0253, -0.0176]. Card: `docs/05_BASELINE_CARD.md`. The test block has not been scored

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
| v0.1 | Standard AutoML | Step 2.5 | M3 | ☐ |
| v0.2 | Advanced algorithms | Step 3.2 | M3 | ☐ |
| v0.3 | Ensemble | Step 3.5 | M3 | ☐ |
| v0.4 | Out-of-course algorithm | Step 3.6–3.8 | M4 | ☐ |

> Step 3.5 (ensemble) and Step 3.6 (out-of-course algorithm) are **two separate
> requirements**. One deliverable cannot satisfy both.
