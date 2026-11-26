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
*TODO(A) — draw it. Figure: `report/figures/algorithm_diagram.png`. A diagram
you drew yourself is also the fastest way to be ready for the defense question
"explain your architecture without notes".*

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

⛔ **Blocked** — needs v0.1–v0.3.

Per Step 3.8, compare against **both** the previous version and the baseline, at
the equal budget fixed in `docs/07_EVALUATION_PROTOCOL.md` §2.1.

| Model | Primary [95 % CI] | Secondary | Brier / ECE | Train time |
|---|---|---|---|---|
| Baseline | | | | |
| v0.3 | | | | |
| **v0.4** | | | | |

Use `src.evaluation.metrics.compare` for the interval on the **difference**, not
two separate intervals: overlapping individual intervals do not imply the
difference is insignificant, and non-overlapping ones are not required for it to
be real.

### 6.1 Reading of the result
*TODO(A) — if `excludes_zero` is false, the conclusion is "no detectable
difference at this sample size", not a winner.*

### 6.2 Calibration
*TODO(A) — neural networks are systematically over-confident (Guo et al., 2017,
ICML). Report Brier and ECE before and after correction, and note that a
strictly monotone calibrator leaves AUC unchanged by construction. Be precise
here: isotonic regression is only weakly monotone and introduces ties, so it can
move AUC slightly — see `tests/test_metrics.py` for the demonstration.*
