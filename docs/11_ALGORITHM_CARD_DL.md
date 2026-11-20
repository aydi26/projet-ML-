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
| 2 | Reference paper | ⚠️ **A must read the paper** | citation filled, numbers deliberately left blank |
| 3 | How the algorithm works | ✅ drafted | independent of the pipeline |
| 4 | Why this algorithm here | 🔶 partial | the L3.x argument needs v0.3 to exist |
| 5 | Implementation | ⛔ blocked | needs the feature matrix from modules 1–2 |
| 6 | Results and comparison | ⛔ blocked | needs v0.1–v0.3 from module 3 |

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
| **Have you read it?** | ☐ *A: tick this, and list the sections you read* |

> **A — do not skip this.** The brief grades fabricated references as a major
> methodological failure, and the sections below were drafted without the paper
> open. The architecture description in §3 is believed accurate, but **every
> numeric claim has been left blank on purpose**: fill them from the paper's own
> tables, and record the table number.
>
> This is also exactly the situation `AI_AUDIT.md` wants documented: an
> AI-drafted description that you verified against the source. Whatever you
> find — confirmation or a correction — is entry **A-4** written for you.

### 2.1 What the paper claims
*TODO(A) — in your own words, one paragraph, after reading. The broad claim is
that deep tabular architectures had not been compared fairly, and that under a
common tuning protocol, simple baselines (MLP, ResNet) are stronger than
previously reported while FT-Transformer is a competitive default. Verify the
exact wording of the claim before paraphrasing it.*

### 2.2 On which data, with what protocol
*TODO(A) — which benchmark datasets, which splits, which tuning budget per
model. This matters: it determines whether their conclusion transfers to our
setting at all, and whether their numbers belong in
`docs/06_SOTA_BENCHMARKS.md`.*

### 2.3 What it reports
*TODO(A) — numbers from the paper's own tables, with the table number.*

| Model | Dataset | Metric | Reported value | Table |
|---|---|---|---|---|
| FT-Transformer | | | | |
| MLP / ResNet | | | | |
| GBDT (XGBoost / CatBoost) | | | | |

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

*TODO(A) — verify against the paper: (a) the exact pre-norm variant, including
whether the first block omits the normalisation on the attention input; (b) the
activation used in the feed-forward network. Correct the equations above if
they differ, and note the correction in `AI_AUDIT.md`.*

### 3.3 Architecture diagram
*TODO(A) — draw it. Figure: `report/figures/algorithm_diagram.png`. A diagram
you drew yourself is also the fastest way to be ready for the defense question
"explain your architecture without notes".*

### 3.4 Hyperparameters

*TODO(A) — fill the last column for every row. "Paper default" is an acceptable
answer **only** if you state it and can say what the parameter controls.*

| Hyperparameter | Value | What it controls | Why this value |
|---|---|---|---|
| `d_token` | | width of every feature token | |
| `n_blocks` | | depth; how many rounds of feature interaction | |
| `n_heads` | | parallel attention subspaces | must divide `d_token` |
| `attention_dropout` | | regularisation on the attention weights | |
| `ffn_dropout` | | regularisation inside the feed-forward block | |
| `residual_dropout` | | regularisation on the residual path | |
| `learning_rate` | | step size | |
| `weight_decay` | | L2 regularisation | |
| `batch_size` | | gradient noise and memory | |
| `max_epochs` / `patience` | | early-stopping budget | **on validation only — see §5.1** |

### 3.5 Computational cost
*TODO(A) — attention is $O(n^2)$ in the number of features, not in the number of
rows, so wide tables cost more than long ones. Record training time, memory and
hardware. If you train on a GPU, state how the result is reproduced without one.*

---

## 4. Why this algorithm for this problem

### 4.1 Architectural argument
*TODO(A) — what can FT-Transformer represent that v0.1–v0.3 cannot? The honest
version of this argument is about explicit feature interactions and about
learned embeddings for high-cardinality categoricals, which a one-hot encoded
GBDT handles poorly. Tie it to a limitation you actually measured.*

### 4.2 The limitation it targets
🔶 *Blocked: cite the L3.x entry from `docs/10_LIMITATIONS_LOG.md` once v0.3
exists. Do not invent one — Step 3.1 requires the motivation to be a measured
limitation, not a plausible one.*

### 4.3 Expected risk — state this before running anything

Tree ensembles frequently still outperform deep models on tabular data:

- Grinsztajn, Oyallon & Varoquaux (2022), *Why do tree-based models still
  outperform deep learning on typical tabular data?*, NeurIPS D&B
- Shwartz-Ziv & Armon (2022), *Tabular Data: Deep Learning is Not All You Need*,
  Information Fusion

**Pre-registered expectation:** *TODO(A) — write what you expect, with a reason,
before you see the result.*

Step 3.8 does **not** require the new algorithm to win. A rigorous negative
result at equal budget is a valid outcome, and saying so in advance is what
turns it from an excuse into a prediction. Under-tuning v0.3 to manufacture a
victory is the methodological failure the brief sanctions.

---

## 5. Implementation

⛔ **Blocked** — needs the feature matrix from modules 1–2 and the shared search
budget from module 3.

| Field | Value |
|---|---|
| File | `src/models/deep.py` |
| From scratch or library? | *TODO(A)* |
| Determinism | *TODO(A) — see `src/utils/seeds.py`* |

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
| **Early stopping on the test set** | stop on validation only | ☐ |
| Normalisation statistics from the full dataset | fit on the training fold only | ☐ |
| Encoder vocabulary built on train + test | fit on train; unseen categories to an explicit `<UNK>` bucket | ☐ |
| Threshold or calibration tuned on test | tune on validation only | ☐ |

> **The first row is the one to watch.** The stopping epoch is a model-selection
> decision. Chosen on test data it contaminates every number reported
> afterwards — and it raises no error, produces no warning, and survives code
> review. Most assistants will write `eval_set=(X_test, y_test)` without
> hesitation. When yours does, that is `AI_AUDIT.md` entry **A-4**.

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
