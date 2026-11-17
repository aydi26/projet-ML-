# 11 — Algorithm Card: Out-of-Course Algorithm (v0.4)

> **Milestone 3 · Owner: Module 4**
> Covers *Step 3.6 — "Choose an algorithm outside the scope of the course, which
> may even be deep learning (Neural Network, DNN, MoE)"*,
> *Step 3.7 — "Explanation of the algorithm and justification of the choice with
> a scientific paper that serves as a reference"*,
> *Step 3.8 — "Implementation of the algorithm, evaluation and comparison with
> previous results and also with the baseline"*.
> Feeds the report section **Algorithm description**.

---

## 1. Is it really out of course scope?

*TODO — Answer honestly. The requirement is an algorithm **outside** the
syllabus. Ensemble methods are already required separately by Step 3.5, so an
ensemble of algorithms seen in class does not satisfy Step 3.6 — presenting one
deliverable for both loses the marks for one of them.*

| Field | Value |
|---|---|
| Algorithm | *TODO* |
| Family | *TODO* |
| Covered in the course? | *TODO — no, and why you are confident* |
| Distinct from the Step 3.5 ensemble? | *TODO* |

---

## 2. Reference paper

| Field | Value |
|---|---|
| Authors | *TODO* |
| Title | *TODO* |
| Venue and year | *TODO* |
| DOI / stable URL | *TODO* |
| **Have you read it?** | *TODO — sections read* |

> The brief grades fabricated references as a major methodological failure.
> Open the paper. An LLM-supplied citation is a hypothesis to verify, not a
> source — and the verification belongs in `AI_AUDIT.md`.

### 2.1 What the paper claims
*TODO — The authors' own claim, in your words. One paragraph.*

### 2.2 On which data, with what protocol
*TODO — Benchmarks used, metric, how performance was measured. This determines
whether their result transfers to your setting at all.*

### 2.3 What it reports
*TODO — The numbers from the paper's own table, with the table number.*

---

## 3. How the algorithm works

*TODO — Write this so that a classmate who has not read the paper understands
it. Criterion 5 (Code Ownership, 3 pts) is graded on whether you can explain
every function and hyperparameter in your module.*

### 3.1 Intuition
*TODO — One paragraph, no equations.*

### 3.2 Formal description
*TODO — The essential equations only. Define every symbol.*

### 3.3 Architecture / structure
*TODO — Diagram or structured description. Figure: `algorithm_diagram.png`.*

### 3.4 Hyperparameters

| Hyperparameter | Value | What it controls | Why this value |
|---|---|---|---|
| *TODO* | | | |

*TODO — Every row needs the last column filled. "Paper default" is acceptable
if you say so and know what it controls.*

### 3.5 Computational cost
*TODO — Training time, memory, hardware. If it needs a GPU, say how the result
is reproduced without one.*

---

## 4. Why this algorithm for this problem

*TODO — The architectural argument: what can it represent that the previous
versions cannot? Reference the specific limitation L3.x from doc 10.
"It is more modern" is not an argument.*

### 4.1 Expected benefit
*TODO*

### 4.2 Expected risk
*TODO — Be honest about the literature. For several problem types there is
published evidence that simpler methods remain competitive or better. If that
applies here, cite it **before** you run the experiment.*

---

## 5. Implementation

| Field | Value |
|---|---|
| File | `src/models/deep.py` |
| Written from scratch or library? | *TODO* |
| If library: which, and what did you configure? | *TODO* |
| Determinism | *TODO — seeds for every RNG involved* |

*TODO — If you use a library, you must still be able to explain what it does.
Criterion 5 explicitly penalises inability to explain "every function,
hyperparameter, and library call" in your own module.*

### 5.1 Leakage risks specific to this algorithm

| Risk | Present? | Control |
|---|---|---|
| Early stopping on the test set | *TODO* | stop on validation only |
| Normalisation statistics from the full dataset | *TODO* | fit on train fold only |
| Encoder vocabulary built on train + test | *TODO* | fit on train, unknown bucket |
| Threshold or calibration tuned on test | *TODO* | tune on validation |

> Early-stopping leakage is the highest-value entry in `AI_AUDIT.md`: it raises
> no error, is invisible in review, and inflates every number reported after it.

---

## 6. Results and comparison

Per Step 3.8, compare against **both** the previous version and the baseline, at
equal budget (doc 07 §2.1).

| Model | Primary metric [95 % CI] | Secondary | Calibration | Train time |
|---|---|---|---|---|
| Baseline | *TODO* | | | |
| v0.3 | | | | |
| **v0.4** | | | | |

### 6.1 Reading of the result
*TODO — Do the intervals overlap? If so, the honest conclusion is "no
detectable difference at this sample size", not a win.*

### 6.2 If it underperforms
*TODO — A rigorous negative result at equal budget is a valid outcome and
Step 3.8 does not require the new algorithm to win. Explain **why**, with the
literature. Do not under-tune the previous version to manufacture a victory —
that is precisely the methodological failure the brief sanctions.*
