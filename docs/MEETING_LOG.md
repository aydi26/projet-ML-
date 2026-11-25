# Meeting Log

Lightweight record of team decisions. Two reasons it exists:

1. A decision nobody wrote down gets re-litigated three times.
2. Criterion 3 rewards a *balanced workload* in `CONTRIBUTIONS.md`; this log is
   the evidence behind that table.

Keep entries short. Five lines per meeting is enough.

---

## Template

```markdown
### YYYY-MM-DD — <topic>
**Present:** …   **Absent:** …
**Decisions:**
- D-N: … (owner: …, deadline: …)
**Open questions:**
- …
**Next meeting:** YYYY-MM-DD
```

---

### 2026-11-20 — Kick-off

**Present:** O, C, R, A
**Decisions:**
- D-1: Dataset selected — Lending Club accepted loans 2007–2018Q4, justification in `docs/00_PROJECT_CHARTER.md` §4
- D-2: Module ownership fixed — O→1, C→2, R→3, A→4. See `ai_governance/CONTRIBUTIONS.md`
- D-3: Branch-per-module workflow; review cycle O→C→R→A→O
- D-4: `nbstripout --install` mandatory on every clone

**Open questions:**
- Confirm the exact milestone deadlines with the instructor (the PDF gives week
  numbers only)
- The two source PDFs disagree on the governance minimum (3–5 entries vs 4–6).
  We follow the stricter brief: 4–6 PROMPT_LOG entries, ≥4 AI_AUDIT findings.

**Next meeting:** *TODO*

---

### 2026-11-25 — Audit of the shared base

**Present:** A (audit), findings to be reviewed by O and C
**Decisions:**
- D-5: Cohort gains a maturity window (`issue_d` 2012-01…2015-12) and the split
  moves to 2014-12-31 / 2015-06-30. Logged in `docs/04` §7 with the measurement.
- D-6: `funded_amnt` / `funded_amnt_inv` leave the leakage blacklist for a new
  `REDUNDANT_COLUMNS` list — they are known at origination, so calling them
  leakage was indefensible; they stay out of the feature set as duplicates of
  `loan_amnt`.
- D-7: `src/data/loading.py` accepts both the Kaggle `.csv.gz` and the Hugging
  Face `.csv`, and the snapshot SHA-256 is recorded in `src/config.py`.
- D-8: Primary metric is **average precision** everywhere (charter, `docs/04`,
  `src/evaluation/metrics.py` and the week-1 specification now agree).

**Open questions:**
- `ORIGINATION_COLUMNS` holds only five fields, so the default feature set has
  about two independent signals and cannot plausibly beat the grade baseline
  (0.231 AP). O to rule on promoting the bureau fields (`dti`, `revol_util`,
  `inq_last_6mths`, `acc_open_past_24mths`, `open_acc`, `total_acc`, `pub_rec`,
  `delinq_2yrs`, `mort_acc`, `loan_amnt`) — this is a point-in-time judgement,
  deliberately left to the module owner. **Measured 2026-11-25:** the 21-field sensitivity
  run reaches 0.2510 average precision, so the allowlist costs 0.042 and is the difference
  between losing to the grade and beating it.
- **Closed 2026-11-25:** the baseline was re-fitted on the corrected split and `docs/05` now
  carries the measured run (validation average precision 0.2095 [0.2055, 0.2139]).
- C, R and A each still owe one PROMPT_LOG entry and one AI_AUDIT finding.

---

## Decision register

Cumulative list of decisions that changed the project's direction. If a decision
is reversed, add a new row rather than editing the old one.

| ID | Date | Decision | Rationale | Reversed by |
|---|---|---|---|---|
| D-1 | 2026-11-20 | Lending Club accepted loans 2007–2018Q4 as the dataset | Time axis, post-outcome columns, realistic imbalance, interpretable fields | — |
| D-2 | 2026-11-20 | Module ownership O→1, C→2, R→3, A→4 | Chained dependencies, review cycle avoids self-review | — |
| D-3 | 2026-11-20 | Out-of-time split, 2016/2017/2018 boundaries | Target rate drifts across vintages | D-5 |
| D-4 | 2026-11-20 | Target = Charged Off/Default vs Fully Paid, 36-month individual loans | Terminal statuses only; one outcome horizon | — |
| D-5 | 2026-11-25 | Maturity window 2012-01…2015-12, split 2014-12 / 2015-06 | The 2018 test block retained 12.1 % of issuance and the label changed meaning across blocks | — |
| D-6 | 2026-11-25 | `funded_amnt`/`funded_amnt_inv` are redundant, not leaky | Committed at listing, equal to `loan_amnt`; mislabelling them as leakage was indefensible | — |
| D-7 | 2026-11-25 | Raw file resolved from either `.csv` or `.csv.gz`, SHA-256 recorded | Kaggle and the Hugging Face mirror ship different suffixes | — |
| D-8 | 2026-11-25 | Average precision is the single primary metric | The charter, `docs/04` and the metric code already used it; the week-1 spec said ROC-AUC | — |
