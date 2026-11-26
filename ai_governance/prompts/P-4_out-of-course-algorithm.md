# P-4 — Out-of-course algorithm and comparison protocol

**Author:** A · **Date:** 2026-11-27 · **Tool:** Claude Opus 5 via Claude Code
**Module:** 4 · **Landed in:** `src/models/deep.py`, `src/automl/v0_4.py`,
`docs/11_ALGORITHM_CARD_DL.md`

> Excerpts. The session also covered the week-1 and week-2 deliverables and an
> audit of modules 1 and 2; only the v0.4 exchanges are reproduced here. Where
> a request is paraphrased rather than quoted it is marked as such.

---

## 1. The bare version, and why it was not used

The under-specified request for this task is one line:

> "Implement FT-Transformer for this dataset and compare it to the other
> models."

It was not run as such. The failure modes were predictable from the module
brief and from `docs/11` section 5.1, and two of the three are silent:

| Failure | Why an assistant produces it | Why review misses it |
|---|---|---|
| `eval_set=(X_test, y_test)` | it is the shape of every deep-learning tutorial | raises nothing, and the number simply looks good |
| early stopping on **validation** | this project's own stub docstring asked for it | it is *safe*, just not comparable: v0.1-v0.3 fit nothing on validation |
| a 5-trial search reported as comparable | 30 trials x 4 folds of a 240 s/epoch model is days | the budget is in a doc, not in the code |

The second is the interesting one. It is not leakage in the catastrophic sense
and a reviewer who knows the rule "never stop on test" would wave it through.
It would still have made v0.4 the only version whose stopping epoch was chosen
on the rows it is scored on.

## 2. The constrained request

Paraphrased from the session, with the parts that did the work kept verbatim:

> Implement FT-Transformer as described in Gorishniy et al., arXiv 2106.11959,
> NeurIPS 2021, and wire it into `src/automl/` as v0.4.
>
> - **Schema.** Training block 306,462 rows, 18 numeric + 3 categorical on the
>   extended feature set, target `target`, train prevalence 0.1325. Validation
>   120,790 rows. The test block is not to be read.
> - **Leakage boundary.** The model may read the training block only. Early
>   stopping must not read validation or test. Carve the stopping holdout by
>   `issue_d` from the end of the training block, so the stopping decision is
>   made on later loans than the fitting rows. *The function must have no
>   parameter capable of receiving a held-out split.*
> - **Fitted state.** Normalisation statistics and the category vocabulary come
>   from the fitting rows only; unseen levels go to a reserved index.
> - **Budget.** Keep 30 trials, the count every other version gets. Cut the
>   cost of a trial instead, and declare exactly how — in a direction that can
>   only disadvantage v0.4.
> - **Assumptions to verify.** That the architecture matches the paper. Quote
>   the paper for the pre-norm variant and the feed-forward activation rather
>   than reproducing them from memory.
> - **Fallback.** If the architecture cannot be trained within budget, report
>   the negative result. Do not reduce the other versions to make room.
> - **Output contract.** The same `run()` shape as v0.1-v0.3, so
>   `record_version` and `summarise_seeds` consume it unchanged.

The clause that mattered most is the italicised one. "Do not stop on test" is
an instruction and instructions decay; "no parameter can receive a held-out
split" is a property, and a test can hold it.

## 3. What the verification changed

| Check | Outcome |
|---|---|
| Architecture against the PDF | **Two departures found** (GELU for ReGLU, uniform pre-norm). Corrected — `AI_AUDIT.md` A-4 |
| Optimiser against Table 12 | **One departure found**: weight decay applied to the tokenizer, LayerNorm and biases. Corrected |
| Leakage boundary | Converted from instruction to property: `train()` has no `X_valid`, asserted by `test_train_has_no_way_to_receive_validation_or_test` |
| Budget claim | Converted to a test: `test_the_search_is_cheaper_than_the_refit` fails if the trial budget ever exceeds the refit budget |
| Does it learn? | 0.2501 validation average precision on a fifth of the training block — plausible for this problem, not the suspicious range that signals leakage |
| Search-space names | `test_every_searched_name_is_accepted_by_the_model` checks them against the model's real signature, so a typo cannot surface two hours into a run |

## 4. What was deliberately not delegated

The **pre-registered expectation** in `docs/11` section 4.3 — that v0.4 loses to
LightGBM, with four reasons and a stated condition that would change my mind —
was written before the full run finished and is mine. An expectation produced
after the result is not a prediction, and an expectation produced by the thing
being evaluated is not independent.

The decision to **keep the corrected architecture despite it scoring slightly
lower** is also mine. The assistant surfaced both numbers; choosing fidelity to
the cited paper over the better number is the judgement, and it is the one the
oral will ask about.
