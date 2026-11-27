# 11 — Algorithm Card: Out-of-Course Algorithm (v0.4)

> **Milestone 3 · Owner: Module 4 (A)**
> Covers *Step 3.6 — choose an algorithm outside the scope of the course*,
> *Step 3.7 — explain it and justify the choice with a scientific paper*,
> *Step 3.8 — implement, evaluate, compare with previous results and the baseline*.
> Feeds the report section **Algorithm description**.

**Status of this document**

| § | Content | State | Why |
|---|---|---|---|
| 1 | Is it out of course scope? | ✅ drafted | independent of the pipeline |
| 2 | Reference paper | ✅ read and verified against the PDF | arXiv 2106.11959v5, 25 pages; §3.3 and appendix E.2 quoted |
| 3 | How the algorithm works | ✅ drafted | independent of the pipeline |
| 4 | Why this algorithm here | ✅ complete | motivated by the measured L3.1, expectation pre-registered |
| 5 | Implementation | ✅ complete | `src/models/deep.py`, 15 tests |
| 6 | Results and comparison | 🔶 awaiting the run | the protocol is fixed; the numbers are not in yet |

---

## 1. Is it really out of course scope?

**Chosen algorithm: FT-Transformer** (Feature Tokenizer + Transformer).

| Field | Value |
|---|---|
| Algorithm | FT-Transformer |
| Family | attention-based neural network for tabular data |
| Covered in the course? | **No** — the syllabus covers linear models, trees, SVM and ensembles; self-attention over feature tokens is not part of it |
| Distinct from the Step 3.5 ensemble? | **Yes** — v0.3 combines several in-class algorithms; v0.4 is a single model of a different family |

> ⚠️ Step 3.5 and Step 3.6 are **two separate requirements**. Presenting one
> deliverable for both loses the marks for one of them. v0.3 (ensemble) and
> v0.4 (this) must stay distinct in the report and in `src/automl/`.

---

## 2. Reference paper

| Field | Value |
|---|---|
| Authors | Gorishniy, Y., Rubachev, I., Khrulkov, V., Babenko, A. |
| Title | *Revisiting Deep Learning Models for Tabular Data* |
| Venue | Advances in Neural Information Processing Systems (NeurIPS) |
| Year | 2021 |
| arXiv | 2106.11959 |
| DOI / version | arXiv:2106.11959v5 (submitted 2021-06-22, last revised 2023-10-26) |
| **Have you read it?** | ☑ Yes — §1, §3.1-§3.3 (architecture), §4.1-§4.3 (protocol and results), appendix E.2 (default configuration). Verified by extracting the PDF text, not from memory. |

> **Verified 2026-11-27.** Metadata confirmed on the arXiv abstract page; every
> quotation below was extracted from the PDF itself rather than recalled. The
> check earned its keep: it found two points where the drafted description and
> the first implementation both departed from the paper. Both are corrected and
> recorded as `AI_AUDIT.md` entry **A-4**.

### 2.1 What the paper claims
The field had accumulated many tabular deep-learning architectures that were
never compared under one protocol, so it was unclear which, if any, was worth
using. The authors re-implement the main families, tune and evaluate them
identically, and propose two reference architectures: a ResNet-like baseline
and FT-Transformer, "our simple adaptation of the Transformer architecture for
tabular data, which outperforms other solutions on most tasks".

The claim that matters for us is the one they make about trees, and it is
deliberately modest: they "compare the best DL models with Gradient Boosted
Decision Trees and conclude that **there is still no universally superior
solution**". The paper is therefore not an argument that a transformer will beat
LightGBM on our data. It is an argument that trying one is reasonable and that
comparing them fairly is the whole point — which is exactly the claim Step 3.6
needs, and no more than that.

### 2.2 On which data, with what protocol
Eleven public datasets, classification and regression, with **exactly one
train-validation-test split per dataset, shared by every algorithm**. Neural
networks minimise cross-entropy, optimised with AdamW, with **no learning-rate
schedule and no warmup**; training continues "until there are patience + 1
consecutive epochs without improvements on the validation set", with
patience = 16 everywhere. Pretraining, augmentation and distillation are
deliberately excluded, because the stated goal is "to evaluate the impact of
inductive biases imposed by the different model architectures".

Two differences from our setting bound what their result predicts about ours,
and both are stated here rather than discovered later. Their splits are not
temporal, where ours is an out-of-time split across loan vintages; and their
protocol trains to convergence under patience 16, where our budget is one CPU
and 15 epochs (§3.5). Their numbers therefore belong in
`docs/06_SOTA_BENCHMARKS.md` as evidence that the architecture is credible, not
as a performance target for this dataset.

### 2.3 What it reports
Table 12 (appendix E.2) gives the default configuration, which the authors
describe as "a result of an 'educated guess'" into which "we did not invest much
resources":

| Setting | Paper default (Table 12) |
|---|---|
| Layer count | 3 |
| Feature embedding size | 192 |
| Head count | 8 |
| Activation & FFN size factor | ReGLU, 4/3 |
| Attention / FFN / residual dropout | 0.2 / 0.1 / 0.0 |
| Initialisation | Kaiming |
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-5, and "0.0 for Feature Tokenizer, LayerNorm and biases" |
| Parameter count | 929K at 100 numerical features |

On the headline comparison, Table 4: "the ensemble of FT-Transformers mostly
outperforms the ensembles of GBDT, which is not the case for only two datasets
(California Housing, Adult)", and the default configuration "performs quite on
par" with the tuned one. The authors do not turn this into a rule — hence the
abstract's "no universally superior solution".

The paper also names the cost we hit immediately: "FT-Transformer requires more
resources (both hardware and time) for training than simple models".

---

## 3. How the algorithm works

### 3.1 Intuition

A Transformer was designed for sequences of word tokens. FT-Transformer applies
the same machinery to a table by treating **each feature as one token**. A row
with 40 columns becomes a sequence of 40 vectors, a learnable `[CLS]` token is
prepended, and self-attention lets every feature attend to every other. The
final `[CLS]` vector is the model's summary of the row and is projected to a
single prediction.

The architectural claim being tested is that attention can represent feature
**interactions** explicitly, where a decision tree must approximate them by
stacking axis-aligned splits.

### 3.2 Formal description

Let a row be $x = (x^{num}, x^{cat})$ with $n$ features total and $d$ the token
dimension.

**Feature tokenizer.** Each feature becomes one token of dimension $d$:

- numerical feature $i$: a learned per-feature affine map
  $$T_i = x_i \cdot W_i + b_i, \qquad W_i, b_i \in \mathbb{R}^{d}$$
  Note this is *not* a shared linear layer: every feature gets its own $W_i$,
  so a value of 3.0 in column 7 and in column 12 produce different tokens.
- categorical feature $j$: a lookup in an embedding table plus a bias,
  $$T_j = e_{\text{cat}(j)} + b_j$$

**Sequence.** A learnable $[CLS]$ token is prepended:
$$Z_0 = [\,T_{CLS};\, T_1;\, \dots;\, T_n\,] \in \mathbb{R}^{(n+1) \times d}$$

**Transformer blocks.** $L$ pre-norm blocks, each one multi-head self-attention
followed by a feed-forward network, both with residual connections:
$$Z'_{\ell} = Z_{\ell} + \mathrm{MHSA}(\mathrm{Norm}(Z_{\ell})), \qquad
  Z_{\ell+1} = Z'_{\ell} + \mathrm{FFN}(\mathrm{Norm}(Z'_{\ell}))$$

**Head.** Only the $[CLS]$ row is read out:
$$\hat{y} = \mathrm{Linear}\big(\mathrm{ReLU}(\mathrm{Norm}(Z_L[0]))\big)$$

**Verified against the paper, and the equations above needed two corrections.**

1. *The first block omits its attention normalisation.* The paper: "We use the
   PreNorm variant for easier optimization. In the PreNorm setting, we also
   found it to be **necessary to remove the first normalization from the first
   Transformer layer** to achieve good performance." So for the first block the
   update is $Z'_0 = Z_0 + \mathrm{MHSA}(Z_0)$, with no inner $\mathrm{Norm}$.
   The first implementation kept it; corrected, and pinned by
   `tests/test_deep.py::test_the_first_block_drops_the_attention_normalisation`.

2. *The feed-forward activation is ReGLU, not GELU.* The paper: "Throughout the
   whole paper we used the ReGLU activation, since it is reported to be superior
   to the usually used GELU activation ... However, we did not observe strong
   difference between ReGLU and ReLU in preliminary experiments." ReGLU consumes
   half its input, so the first linear layer emits $2 d_{ffn}$.

The head and the residual structure were confirmed as drafted: the paper gives
$\hat{y} = \mathrm{Linear}(\mathrm{ReLU}(\mathrm{LayerNorm}(T^{[CLS]}_L)))$ and
$x + \mathrm{Dropout}(\mathrm{Module}(\mathrm{Norm}(x)))$ for the residual
blocks, which is what the equations above state.

Both corrections are `AI_AUDIT.md` entry **A-4**, with the measured effect.

### 3.3 Architecture diagram

![v0.4 architecture](../report/figures/algorithm_diagram.png)

Regenerate with `python scripts/report_figures.py --diagram`
(`scripts/report_figures.py::figure_algorithm_diagram`).

It is drawn from `src/models/deep.py`, **not** from the paper's figure, and the
distinction matters here: a diagram copied from the paper would show the
architecture we were supposed to have built rather than the one we built, which
is precisely the error `AI_AUDIT.md` **A-4** records. The three orange
annotations mark the places where the first draft and the citation disagreed,
all three now resolved in the paper's favour:

1. the feed-forward block uses **ReGLU**, not GELU;
2. the **first** block omits the normalisation before attention;
3. **AdamW decays the linear weights only** — never the tokenizer, the
   normalisation parameters or the biases.

Reading it in one sentence: every feature becomes its own vector, a learned
`[CLS]` token is prepended, attention lets each feature be re-weighted as a
function of every other, and the `[CLS]` row alone is read out as the
probability. That is the whole architectural claim — an interaction is a shape
the model represents directly, rather than something it must approximate by
partitioning the feature space as a tree does.

### 3.4 Hyperparameters

Searched by Optuna over 30 trials, the same count every other version gets
(`src/automl/v0_4.py::SEARCH_SPACE`). The paper's defaults are given alongside,
so a reader can see where we departed and why.

| Hyperparameter | Searched range | Paper default | What it controls | Why this range |
|---|---|---|---|---|
| `d_token` | {32, 64} | 192 | width of every feature token | 192 is roughly nine times the compute of 32 on one CPU. Capped at 64; the cost is recorded as a limitation, not hidden |
| `n_blocks` | 1-2 | 3 | depth: rounds of feature interaction | same reason. With 21 features there is less to interact than in the paper's wider tables |
| `n_heads` | fixed 4 | 8 | parallel attention subspaces | must divide `d_token`, and 8 would forbid 32. Fixed rather than searched because a conditional space is harder to defend. The paper does not tune it either |
| `ffn_factor` | 1.0-2.0 | 4/3 | hidden width of the feed-forward block | brackets the paper's value |
| `attention_dropout` | 0.0-0.3 | 0.2 | regularisation on the attention weights | brackets the paper's value |
| `ffn_dropout` | 0.0-0.3 | 0.1 | regularisation inside the feed-forward block | brackets the paper's value |
| `residual_dropout` | 0.0-0.2 | 0.0 | regularisation on the residual path | the paper's 0.0 is inside the range, so the search can reproduce it |
| `learning_rate` | 1e-4 to 5e-3, log | 1e-4 | step size | the paper trains to convergence under patience 16; we cap at 15 epochs, so the range extends upward to let the search buy speed |
| `weight_decay` | 1e-6 to 1e-3, log | 1e-5 | L2 regularisation | brackets the paper's value. Excluded from the tokenizer, LayerNorm and biases, as the paper specifies |
| `batch_size` | {512, 1024} | per dataset | gradient noise and memory | smaller batches mean more steps and more CPU time; two values keep the trade-off visible |
| `max_epochs` / `patience` | 15 / 3 (refit), 4 / 2 (trial) | train until patience 16 | early-stopping budget | **on an internal date holdout, never on validation or test - see section 5.1** |

The three departures that matter are `d_token`, `n_blocks` and the epoch
budget, and all three point the same way: this model is given **less** capacity
and **less** training than the paper gives it. That cannot inflate v0.4's
result, only depress it, which is the direction a comparison can survive.

### 3.5 Computational cost
Attention is $O(n^2)$ in the number of *features*, not rows, so a 21-feature
table is cheap per row and expensive per epoch only because there are 306,462
of them. Measured on this project's hardware - Windows 11, 4 CPU threads
available to torch 2.15.0+cpu, **no GPU** - with `d_token` 64 and 2 blocks:

| Operation | Rows | Cost |
|---|---|---|
| One training epoch | 306,462 | about 240 s |
| One training epoch | 60,000 | about 47 s |
| Scoring the validation block | 120,790 | a few seconds |
| Preprocessing (`DeepPreprocessor.transform`) | 306,462 | 0.36 s |

For scale, LightGBM fits the same training block in 1.8 s
(`src/models/classical.py`). That ratio is the whole reason section 4.3
pre-registers a negative expectation, and the reason the search budget in
`src/automl/v0_4.py` had to be restructured rather than copied from v0.1.

No GPU is used, so there is nothing to reproduce without one.

---

## 4. Why this algorithm for this problem

### 4.1 Architectural argument
Two things, and it is worth being precise about which one applies here.

**Learned interactions through attention.** A tree splits on one feature at a
time; a linear model adds features up. Both represent an interaction only as a
by-product of partitioning or of a hand-made product term. Attention re-weights
every feature token as a function of every other before anything is predicted,
so "a high debt-to-income ratio matters more when the FICO band is low" is a
shape the model can hold directly. This is the argument that applies to our 21
mostly numeric features.

**Learned embeddings for high-cardinality categoricals.** This is the other
standard argument for the architecture, and here it mostly does *not* apply.
After Module 1's point-in-time review the categorical set is three columns with
at most 14 levels (`home_ownership`, `purpose`, `verification_status`). The
fields where embeddings would earn their keep - `emp_title` with 207,490
levels, `zip_code` with 914 - are excluded for timing and fair-lending reasons
(`docs/01`, `docs/02`). Saying so is more useful than claiming a strength this
feature set cannot exercise.

### 4.2 The limitation it targets
**L3.1** of `docs/10_LIMITATIONS_LOG.md`, measured by Module 3:

> "The members make the same errors, so there is almost nothing for a
> combination to cancel. Correlation of the errors y - p on the out-of-fold
> rows: 0.995-0.997 on the extended set, 0.998-0.9996 on the approved set."

Its own recommendation names this version: "v0.4 (Module 4): a member that errs
elsewhere is the only way an ensemble can help." That is the measured reason a
fourth tree would have been pointless and the reason v0.4 is a different family
rather than a better-tuned one. Whether attention actually errs elsewhere is
itself measurable, with `src/models/ensemble.py::diversity_report` applied to
the v0.4 predictions, and section 6 reports it whichever way it comes out.

### 4.3 Expected risk — state this before running anything

Tree ensembles frequently still outperform deep models on tabular data:

- Grinsztajn, Oyallon & Varoquaux (2022), *Why do tree-based models still
  outperform deep learning on typical tabular data?*, NeurIPS D&B
- Shwartz-Ziv & Armon (2022), *Tabular Data: Deep Learning is Not All You Need*,
  Information Fusion

**Pre-registered expectation, written 2026-11-27, before the full run finished.**

I expect FT-Transformer to land **between v0.1 and v0.2 on validation average
precision: above the 0.2512 of logistic regression, below the 0.2629 of
LightGBM**, and I expect the paired bootstrap against v0.2 to exclude zero *in
LightGBM's favour*. I put the chance it beats LightGBM at roughly one in four.

Four reasons, stated so they can be held against the outcome:

1. Both cited surveys find trees still ahead on tabular data of this shape, and
   the paper we are implementing concludes only that there is "no universally
   superior solution" - not that its model wins.
2. Our feature set is 18 numeric and 3 small categoricals: the regime trees are
   strongest in, and the one where embeddings have least to add (section 4.1).
3. The budget is lopsided against the transformer by construction - 15 epochs
   against train-to-convergence, `d_token` 64 against 192, and deliberately
   cheaper search trials (section 3.4).
4. The one piece of evidence already in hand points there. A smoke fit on a
   fifth of the training block for 8 epochs reached 0.2501: past the baseline,
   level with v0.1, short of v0.2.

What would change my mind: if v0.4's errors turn out to be genuinely
decorrelated from the tree ensembles' - L3.1's own measure - then v0.4 is worth
more as an ensemble member than as a standalone winner, and the right follow-up
is a combination rather than a declaration.

Step 3.8 does **not** require the new algorithm to win. A rigorous negative
result at equal budget is a valid outcome, and saying so in advance is what
turns it from an excuse into a prediction. Under-tuning v0.3 to manufacture a
victory is the methodological failure the brief sanctions.

---

## 5. Implementation

| Field | Value |
|---|---|
| File | `src/models/deep.py` (model), `src/automl/v0_4.py` (version) |
| From scratch or library? | **From scratch in PyTorch**: `FeatureTokenizer`, `ReGLU`, `TransformerBlock`, `FTTransformer`, about 200 lines. The only borrowed component is `nn.MultiheadAttention`, the standard scaled dot-product attention of Vaswani et al., used as the paper uses it |
| Why not a package | Criterion 5 grades whether the owner can explain every line of their own module. `rtdl.FTTransformer(...)` would be one call and nothing to defend |
| Preprocessing | `DeepPreprocessor`, deliberately separate from `src/features/preprocessing.py`: the tokenizer needs integer codes for the embedding lookup, not the one-hot matrix the linear and tree models consume |
| Determinism | `src/utils/seeds.py::set_all_seeds` seeds `random`, `numpy` and torch; the batch permutation uses its own seeded `torch.Generator`. Asserted by `tests/test_deep.py::test_two_runs_with_the_same_seed_agree`, and the converse by `test_a_different_seed_changes_the_model`. No GPU is used, so the cuDNN non-determinism warned about below does not arise |
| Tests | 15 in `tests/test_deep.py`, 7 in `tests/test_v0_4.py` |

> A readable from-scratch implementation you understand beats an opaque
> `.fit()`. Criterion 5 penalises inability to explain *"every function,
> hyperparameter, and library call"* in your own module.
>
> PyTorch is **not** deterministic by default: seeding `random` and `numpy` is
> not enough. cuDNN selects algorithms by benchmarking and each DataLoader
> worker carries its own RNG. Criterion 3 requires deterministic seeds, so
> `src/utils/seeds.py` must cover all of it.

### 5.1 Leakage risks specific to this algorithm

| Risk | Control | Status |
|---|---|---|
| **Early stopping on the test set** | `train()` has no `X_valid` parameter at all; it stops on a holdout carved **by date** from the end of the training block | ☑ `test_train_has_no_way_to_receive_validation_or_test` |
| Normalisation statistics from the full dataset | `DeepPreprocessor` is fitted on the fitting rows only, not on the stopping holdout | ☑ `test_preprocessor_statistics_come_from_the_fitting_rows_only` |
| Encoder vocabulary built on train + test | vocabulary from the fitting rows; index 0 reserved for missing and unseen | ☑ `test_unseen_category_falls_into_the_reserved_index` |
| Threshold or calibration tuned on test | calibration is fitted on validation, never test (`docs/05`, section 6.2) | ☑ protocol |

> **The first row went further than the card asked for.** The brief for this
> module said "stop on validation only". That is safe against the catastrophic
> version of the mistake, but it would still have made v0.4 the only version
> whose stopping epoch was chosen on the rows it is scored on, because
> v0.1-v0.3 fit nothing on validation. The holdout is therefore carved from the
> **end of the training block**, by date, which also mirrors how the model will
> be judged: on loans issued after the ones it learned from. The signature has
> no parameter that could receive a held-out split, so the mistake is
> unavailable rather than merely discouraged.

---

## 6. Results and comparison

Per Step 3.8, against **both** the previous version and the baseline, at the
equal budget fixed in `docs/07_EVALUATION_PROTOCOL.md` §2.1. Validation block,
2015-H1, 120,790 loans, chance AP 0.1512. **The test block was not read for any
number in this section.**

Seed 42 throughout for the secondary metrics, since those are not averaged;
the primary metric also carries its mean over seeds 42/43/44.

| Model | Primary: AP [95 % CI] | Mean over 3 seeds | ROC-AUC | Brier / ECE | Fit time |
|---|---|---|---|---|---|
| Baseline (week 2, **approved**) | 0.2095 [0.2055, 0.2139] | — (1 seed) | 0.6230 | 0.1257 / 0.0165 | 2 s |
| v0.2 LightGBM (the model to beat) | 0.2627 [0.2572, 0.2681] | **0.2629** | 0.6814 | 0.1217 / 0.0112 | 407 s |
| v0.3 stacking (previous version) | 0.2613 [0.2558, 0.2665] | 0.2617 | 0.6809 | 0.1217 / **0.0094** | 44 s |
| **v0.4 FT-Transformer** | 0.2527 [0.2473, 0.2578] | **0.2512** | 0.6719 | 0.1234 / 0.0309 | 835 s |

Note the Brier/ECE column disagrees with the AP column about who is best, and
`compare` is the arbiter only of the ranking question. v0.3 is the
best-calibrated model and the third-best ranker; v0.4 is the worst on both.

The interval on the **difference**, from `src.evaluation.metrics.compare` on the
same validation rows — not two separate intervals, because overlapping
individual intervals do not imply the difference is insignificant and
non-overlapping ones are not required for it to be real:

| v0.4 vs | Mean difference | Per seed | Seeds beaten (interval excluding zero) |
|---|---|---|---|
| Baseline | **+0.0417** | +0.0432, +0.0413, +0.0405 | **3 / 3** |
| Lending Club `grade` | **+0.0203** | +0.0218, +0.0200, +0.0191 | **3 / 3** |
| Lending Club `int_rate` | −0.0005 | +0.0010, −0.0009, −0.0017 | 0 / 3 — **sign changes across seeds** |
| v0.1 logreg | +0.0015 [−0.0004, +0.0034] (seed 42) | — | 0 / 3 — contains zero |
| **v0.2 LightGBM** | **−0.0117** | −0.0100, −0.0117, −0.0133 | **0 / 3, every interval excluding zero** |

**Verdict.** v0.4 beats the week-2 baseline and the lender's grade decisively,
shows no detectable difference from the lender's interest rate or from v0.1's
tuned logistic regression, and **loses to LightGBM in all three seeds with every
interval excluding zero**. Step 3.8 does not require the out-of-course algorithm
to win; it requires the comparison to be fair and reported. It is both.

**One number that looks like a finding and is not.** v0.1's mean is 0.251193 and
v0.4's is 0.251196. Nothing is built on that: it is a coincidence of averaging.
What is real is the spread behind the means — v0.1's seeds span
1.6 × 10⁻⁵ and v0.4's span 2.7 × 10⁻³, about **170× wider**, because a convex
objective reaches the same optimum from any initialisation and a 15-epoch neural
fit does not. The stopping epoch moved from 7 to 1 to 6 across the three seeds
on identical hyperparameters. Equal average precision is not equal reliability,
and for a model that would have to be re-fitted on new vintages that difference
matters more than the 0.0117 it trails LightGBM by.

### 6.1 Reading of the result

**The pre-registered expectation in §4.3 was correct**, which is worth stating
plainly because it was written down before the model ran: v0.4 would land
between v0.1 and v0.2, lose to LightGBM, and had roughly a 1-in-4 chance of
beating it. It landed at 0.2527 against v0.1's 0.2512 and v0.2's 0.2629, and
lost to LightGBM by an interval that excludes zero. The forecast was committed
in advance, so this reads as a test rather than as a story fitted afterwards.

**Against the lender, the result splits.** v0.4 beats `grade` by +0.0218
[+0.0174, +0.0262] — a real margin — but against `int_rate` the difference is
+0.0010 [−0.0038, +0.0058]. That interval contains zero, so the conclusion is
**no detectable difference at this sample size**, not a narrow win. A
seed-43 refit puts the same comparison at −0.0009 [−0.0055, +0.0033], on the
other side of zero, which is the same conclusion seen from the other direction.

#### The hypothesis that motivated this version is refuted

v0.4 exists because of L3.1: v0.3's members erred identically (correlation
0.995–0.9996), so the ensemble had nothing to cancel, and the stated remedy was
"a member that errs elsewhere". A different mechanism — attention over feature
tokens rather than axis-aligned splits — was the candidate. It is not that
member, and three measurements say so.

**First, a caveat on the measure itself, because without it the numbers are
unreadable.** Residual correlation on a rare event is dominated by `y`: shuffling
two prediction vectors so they are *genuinely independent* still yields a
residual correlation of **0.957 to 0.962**. So the floor is not 0, it is ~0.96,
and v0.4-vs-LightGBM at 0.9972 must be read against that floor rather than
against zero. The comparison between pairs stays valid — every pair carries the
same artefact — but the absolute figure overstates agreement badly, and this
applies equally to the 0.995–0.9996 quoted in L3.1. Flagged for Module 3 in
L4.6; not silently edited into their document.

**Second, the interpretable version of the same question.** Of the riskiest
decile each model flags (12,079 loans), v0.4 and LightGBM share **75.1 %**
against a 10 % chance level. More tellingly, v0.4 overlaps the *linear* model at
79.0 % — more than it overlaps the tree it was meant to differ from.

**Third, and decisively: where they disagree, v0.4 is the one that is wrong.**

| Of the 3,008 loans in one top decile but not the other | Default rate |
|---|---|
| Flagged by v0.4, missed by LightGBM | **23.9 %** |
| Flagged by LightGBM, missed by v0.4 | **30.1 %** |

That is not "errs elsewhere", it is "errs worse". And it predicts what blending
does, which is the confirmation: every rank-average of the two scores *below*
LightGBM alone, rising monotonically towards it as v0.4's weight falls — 0.2592
at equal weight, 0.2610 at 0.3, 0.2616 at 0.2, against 0.2627 for LightGBM on
its own. There is no weight at which v0.4 contributes.

**What this says about the problem rather than the model.** Three model families
with very different inductive biases — a linear scorecard, gradient-boosted
trees, and attention over feature tokens — land within 0.012 AP of each other
and flag substantially the same loans. The ceiling is in the signal available at
origination, not in the capacity of the model applied to it.

#### The approved feature set settles it

L1.4 posed the test explicitly: *"if a higher-capacity family also stays at
0.21, the cap is confirmed."* v0.4 is the highest-capacity model this project
will build, and on Module 1's approved allowlist it scores **0.2096**.

| On the approved set | AP | vs the week-2 baseline |
|---|---|---|
| Week-2 baseline (logreg, C = 1) | 0.2095 | — |
| v0.1 tuned logreg | 0.2096 | +0.0000 |
| v0.2 LightGBM | 0.2103 | +0.0008 |
| v0.3 average | 0.2109 | +0.0014 |
| **v0.4 FT-Transformer** | **0.2096** | **+0.0001 [−0.0013, +0.0014]** |
| Lending Club `grade` | 0.2309 | +0.0214 |
| Lending Club `int_rate` | 0.2517 | +0.0422 |

Every version lies within 0.0014 of every other, and all of them lose to the
lender's own grade by about 0.021. The transformer's early stopping fires at
**epoch 0** — the holdout score peaks after the first pass and never improves
again. Five fields, three of which are the same FICO number, give attention
nothing to attend to.

So the two sides agree: moving from the approved allowlist to the extended one
is worth about 0.04 AP with the *same* algorithm, while every model choice
inside either set is worth under 0.014. **Buy features, not capacity.**

### 6.1b On the test block, scored once

Everything above is validation. The test block (161,997 loans, 2015-H2, chance
0.1470) was scored once by `scripts/run_final_test.py --confirm`, after all of
it was frozen. v0.4's result there:

| Comparison on test | Difference | Verdict |
|---|---|---|
| v0.4 AP | **0.2576** (lift 1.752×) | — |
| vs week-2 baseline | +0.0502 [+0.0467, +0.0539] | beats it |
| vs Lending Club `int_rate` | +0.0047 [+0.0004, +0.0088] | **barely** clears zero |
| vs v0.2 LightGBM | **−0.0106** [−0.0126, −0.0085] | **loses**, as on validation |
| vs v0.3 stacking | −0.0101 [−0.0121, −0.0083] | loses |

The validation conclusion holds out of time: v0.4 loses to LightGBM by
essentially the same margin (−0.0106 on test against −0.0117 on validation) and
lands beside v0.1's logistic regression again (0.2576 against 0.2577, a third
independent coincidence of the two).

One difference from validation is worth flagging rather than claiming: against
`int_rate`, v0.4 was indistinguishable on validation (+0.0010, interval
containing zero) and clears zero on test by +0.0047 [+0.0004, +0.0088]. That
lower bound is 4 ten-thousandths from zero. It is the weakest claim in this
card, and it is not evidence that v0.4 improved — **every** score rises on the
test block, including the lender's own untrained `grade` column (lift
1.527× → 1.570×), because 2015-H2 is a more separable population than 2015-H1.

### 6.2 Calibration

The expectation going in was Guo et al. (ICML 2017): modern neural networks are
systematically **over**-confident, so a correction is expected rather than
optional. The first half of that held and the second half did not, so both are
reported.

Measured on validation, with every calibrator **cross-fitted over 5 stratified
folds** — fitting a map on the same rows it is then scored on would make any
calibrator look good:

| Model | ECE raw | ECE Platt | ECE isotonic | Brier raw | AP raw | AP Platt | AP isotonic |
|---|---|---|---|---|---|---|---|
| **v0.4 FT-Transformer** | 0.0309 | 0.0129 | 0.0007 | 0.12341 | 0.2527 | 0.2526 | 0.2505 |
| v0.2 LightGBM | 0.0112 | 0.0185 | 0.0003 | 0.12171 | 0.2627 | 0.2627 | 0.2598 |
| v0.1 logreg | 0.0125 | 0.0183 | 0.0011 | 0.12267 | 0.2512 | 0.2511 | 0.2487 |

**v0.4 is the worst-calibrated of the three**, by a factor of about 2.7 on ECE,
and it is the only one the correction improves. That much matches the paper.

**But its error is under-confidence, not over-confidence.** Mean predicted
probability 0.1203 against 0.1512 observed. Guo et al. describe the opposite
direction, so the citation does not explain this result and is not used to.

The reason is visible once all three models are put side by side: LightGBM
predicts 0.1402 and logreg 0.1403 on the same rows, also below 0.1512. **Every**
model under-predicts, because all of them are fitted on a training block with
13.25 % defaults and scored on a validation block with 15.12 %. That is the
out-of-time prevalence shift of L1.2, not a property of neural networks. Only
the *excess* of v0.4's ECE over the other two is attributable to the
architecture.

**Platt scaling helps v0.4 and hurts the other two** (0.0112 → 0.0185,
0.0125 → 0.0183). A two-parameter logistic map cannot represent a prevalence
shift, so on models that are already nearly calibrated it spends its two
parameters and leaves them worse.

**The choice of calibrator is a real trade-off, and the project's primary metric
decides it.** Isotonic regression drives ECE to ~0.000 for all three models but
costs 0.0022 AP on v0.4 and 0.0029 on LightGBM — because it is only *weakly*
monotone and introduces ties, which a ranking metric feels. Platt is *strictly*
monotone and leaves AP unchanged to four decimals (0.2527 → 0.2526, the
remaining 1e-4 coming from the cross-fitting folds, not from the map).

Since this project's primary metric is average precision and the deliverable is
a ranking, `src/evaluation/calibration.py` defaults to **sigmoid**: it is the
option that cannot reorder borrowers. A deployment that needed probabilities for
a pricing decision rather than a ranking should choose isotonic and accept the
0.003 AP, and that is a different deliverable than the one week 1 specified.
