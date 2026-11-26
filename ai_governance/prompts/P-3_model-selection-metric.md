# P-3 transcript excerpt: model selection, tuning and metric choice (module 3)

**Status:** excerpts. The session ran in Claude Code (Claude Opus 5.5) on
2026-11-26, in French; R's messages are quoted verbatim with an English
translation, the assistant's replies are summarised. The full session
transcript is kept by R and can be appended before submission.

## 1. Bare prompt

> « j'ai mergé la PR, on commence le module 3 (la partie de R) »
> *(I merged the PR, let's start module 3, R's part.)*

> « déjà au vu de toute la partie déjà faite (le travail de O et de C) donne-moi
> les meilleurs axes pour faire ma partie »
> *(Given everything O and C have done, give me the best directions for my part.)*

No metric, budget, feature set, split or seed policy was stated.

## 2. Constraints R then fixed (answers to the assistant's questions)

| Question asked by the assistant | R's answer |
|---|---|
| Feature set | « Les 6 + variante étendue » — the six approved fields as the headline, the 21-field set as a sensitivity only |
| Working mode | « Pas à pas » — one brick at a time, each validated before the next |
| Plan: Optuna TPE, 30 trials × 4 rolling-origin folds for every family, average precision, 3 seeds | « oui, je valide le plan, écris pipeline.py » |
| Where the faster bootstrap goes | « Dans metrics.py d'A » (module 4's file, to be reviewed by A) |
| v0.2 families after a timing screen | « RF + LightGBM » |
| v0.3 combination | « Moyenne + stacking » |
| Runs | « commite mais ne lance aucun run » — R launched the v0.2 and v0.3 runs himself |

## 3. Outputs rejected or corrected (see the P-3 entry)

- The default model builder of the search called `build_model` without the
  feature columns; `build` was made a required argument.
- L1 penalties in the search spaces: measured 30–49 s per fit for no AP gain,
  removed.
- The run seed did not reach the models: the three "seeds" only reordered the
  TPE trials. Fixed by passing `seed` to every constructor.
- The v0.2 timing screen printed validation AP before tuning: disclosed in
  `docs/10_LIMITATIONS_LOG.md` (v0.2) and in PROMPT_LOG.
- The v0.3 fold score compared 3 windows with 4: AI_AUDIT A-3.
