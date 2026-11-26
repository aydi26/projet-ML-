"""Out-of-course algorithm (v0.4): FT-Transformer. Owner: Module 4.

Step 3.6-3.8. Algorithm, reference paper and hyperparameter justification:
docs/11_ALGORITHM_CARD_DL.md.

Criterion 5 grades whether you can explain "every function, hyperparameter, and
library call" in your own module, so this is a direct implementation of the
architecture in Gorishniy et al. (NeurIPS 2021) rather than a call into a
package. It is about 200 lines of PyTorch and every one of them is defensible
at the oral.

The architecture, in the order the data flows:

    FeatureTokenizer    every feature becomes a d_token vector. A numeric
                        feature x_j contributes x_j * W_j + b_j (one learned
                        direction per feature, scaled by the value); a
                        categorical level contributes its embedding. A [CLS]
                        token is appended. Output: (batch, n_features + 1, d_token).
    TransformerBlock    pre-norm residual block, repeated n_blocks times:
                        LayerNorm -> multi-head self-attention -> +residual,
                        then LayerNorm -> feed-forward -> +residual. Attention
                        lets every feature token condition on every other, which
                        is how the model represents interactions without the
                        axis-aligned splits a tree uses.
    Head                LayerNorm -> ReLU -> Linear on the [CLS] token only,
                        giving one logit.

Why pre-norm and not post-norm: the paper's own ablation reports it is what
makes the model trainable without a learning-rate warmup schedule, which keeps
this implementation short enough to defend.

Leakage controls specific to this module (doc 11 section 5.1):
  - normalisation statistics and the category vocabulary are fitted inside
    `fit_preprocessor` on the rows handed to it, never on validation or test;
  - unseen categories fall into a reserved index 0, so a level that appears
    only after the training block cannot shift any other embedding;
  - early stopping reads an internal holdout carved by DATE from the end of the
    training block, never validation and never test. The module docstring used
    to say "validation"; an internal holdout is strictly stronger, because
    v0.1-v0.3 never fit anything on validation either, and using it here would
    have made v0.4 the only version whose stopping epoch was chosen on the rows
    it is scored on.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.config import SEED

# Index 0 of every categorical embedding is reserved for "missing or unseen".
UNKNOWN_INDEX = 0


# ---------------------------------------------------------------------------
# Preprocessing. Separate from src/features/preprocessing.py on purpose: the
# tokenizer needs integer codes for the embedding lookup, not the one-hot
# matrix the linear and tree models consume.
# ---------------------------------------------------------------------------
@dataclass
class DeepPreprocessor:
    """Median-impute and standardise numerics; map categories to codes.

    Everything here is *fitted*, so it must only ever see training rows. The
    fitted state is three small arrays per column, all taken from `fit`.
    """

    numeric: list[str]
    categorical: list[str]
    medians_: np.ndarray = field(default_factory=lambda: np.empty(0))
    means_: np.ndarray = field(default_factory=lambda: np.empty(0))
    stds_: np.ndarray = field(default_factory=lambda: np.empty(0))
    vocabularies_: dict[str, dict[Any, int]] = field(default_factory=dict)

    def fit(self, X: pd.DataFrame) -> "DeepPreprocessor":
        num = X[self.numeric].to_numpy(dtype=float) if self.numeric else np.empty((len(X), 0))
        self.medians_ = np.nanmedian(num, axis=0) if num.size else np.empty(0)
        # A column that is entirely missing would give a NaN median; impute 0.
        self.medians_ = np.nan_to_num(self.medians_, nan=0.0)
        filled = np.where(np.isnan(num), self.medians_, num) if num.size else num
        self.means_ = filled.mean(axis=0) if filled.size else np.empty(0)
        std = filled.std(axis=0) if filled.size else np.empty(0)
        # A constant column has zero variance; dividing by 1 leaves it at 0.
        self.stds_ = np.where(std > 1e-12, std, 1.0) if std.size else np.empty(0)

        self.vocabularies_ = {}
        for column in self.categorical:
            levels = sorted(map(str, pd.Series(X[column]).dropna().unique()))
            # Codes start at 1; 0 stays reserved for missing and unseen.
            self.vocabularies_[column] = {level: i + 1 for i, level in enumerate(levels)}
        return self

    def cardinalities(self) -> list[int]:
        """Embedding table size per categorical feature, including index 0."""
        return [len(self.vocabularies_[c]) + 1 for c in self.categorical]

    def transform(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if self.numeric:
            num = X[self.numeric].to_numpy(dtype=float)
            num = np.where(np.isnan(num), self.medians_, num)
            num = (num - self.means_) / self.stds_
        else:
            num = np.empty((len(X), 0))

        if self.categorical:
            codes = np.zeros((len(X), len(self.categorical)), dtype=np.int64)
            for j, column in enumerate(self.categorical):
                # A vectorised dictionary lookup: `Series.map` on a dict is a
                # hash join, where a per-row lambda would be a Python call per
                # row. This runs once per trial of the v0.4 search, so it is
                # worth the two extra lines. Missing and unseen levels both
                # become NaN here and are filled with the reserved index.
                values = pd.Series(X[column]).astype("string").map(self.vocabularies_[column])
                codes[:, j] = values.fillna(UNKNOWN_INDEX).to_numpy(dtype=np.int64)
        else:
            codes = np.zeros((len(X), 0), dtype=np.int64)
        return num.astype(np.float32), codes


# ---------------------------------------------------------------------------
# The architecture
# ---------------------------------------------------------------------------
class FeatureTokenizer(nn.Module):
    """Turn a row into one d_token vector per feature, plus a [CLS] token.

    A numeric feature gets a learned direction scaled by its value; this is the
    paper's choice and it is what lets a single scalar occupy a whole token
    without being binned first. A categorical feature gets a plain embedding.
    """

    def __init__(self, n_numeric: int, cardinalities: list[int], d_token: int):
        super().__init__()
        self.n_numeric = n_numeric
        self.d_token = d_token

        if n_numeric:
            self.numeric_weight = nn.Parameter(torch.empty(n_numeric, d_token))
            self.numeric_bias = nn.Parameter(torch.empty(n_numeric, d_token))
        else:
            self.register_parameter("numeric_weight", None)
            self.register_parameter("numeric_bias", None)

        self.embeddings = nn.ModuleList(
            [nn.Embedding(cardinality, d_token) for cardinality in cardinalities]
        )
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_token))

        # Uniform(-1/sqrt(d), 1/sqrt(d)) for every token parameter, as in the
        # reference implementation: it keeps the pre-attention scale of a
        # numeric token and an embedding token comparable.
        bound = 1.0 / math.sqrt(d_token)
        for parameter in (
            [self.numeric_weight, self.numeric_bias] if n_numeric else []
        ) + [self.cls_token] + [e.weight for e in self.embeddings]:
            nn.init.uniform_(parameter, -bound, bound)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        tokens = []
        if self.n_numeric:
            # (batch, n_numeric, 1) * (1, n_numeric, d) -> (batch, n_numeric, d)
            tokens.append(x_num.unsqueeze(-1) * self.numeric_weight + self.numeric_bias)
        if self.embeddings:
            tokens.append(
                torch.stack([e(x_cat[:, j]) for j, e in enumerate(self.embeddings)], dim=1)
            )
        batch = x_num.shape[0]
        tokens.append(self.cls_token.expand(batch, -1, -1))
        return torch.cat(tokens, dim=1)


class ReGLU(nn.Module):
    """Gated linear unit with a ReLU gate: split in half, ReLU one, multiply.

    The paper uses ReGLU throughout (Shazeer 2020), noting it is reported to
    beat GELU while they "did not observe strong difference between ReGLU and
    ReLU in preliminary experiments". Implemented because the report cites that
    paper as the justification for the architecture: a deviation would have to
    be defended, and this one costs four lines.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = x.chunk(2, dim=-1)
        return value * torch.relu(gate)


class TransformerBlock(nn.Module):
    """One pre-norm block: attention then feed-forward, each with a residual.

    `first` drops the normalisation on the attention input. The paper: "In the
    PreNorm setting, we also found it to be necessary to remove the first
    normalization from the first Transformer layer to achieve good performance."
    """

    def __init__(
        self, d_token, n_heads, d_ffn, attention_dropout, ffn_dropout, residual_dropout,
        *, first: bool = False,
    ):
        super().__init__()
        self.norm_attention = nn.Identity() if first else nn.LayerNorm(d_token)
        self.attention = nn.MultiheadAttention(
            d_token, n_heads, dropout=attention_dropout, batch_first=True
        )
        self.norm_ffn = nn.LayerNorm(d_token)
        # ReGLU halves its input, so the first Linear emits 2 * d_ffn.
        self.ffn = nn.Sequential(
            nn.Linear(d_token, 2 * d_ffn),
            ReGLU(),
            nn.Dropout(ffn_dropout),
            nn.Linear(d_ffn, d_token),
        )
        self.residual_dropout = nn.Dropout(residual_dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        normed = self.norm_attention(tokens)
        attended, _ = self.attention(normed, normed, normed, need_weights=False)
        tokens = tokens + self.residual_dropout(attended)
        tokens = tokens + self.residual_dropout(self.ffn(self.norm_ffn(tokens)))
        return tokens


class FTTransformer(nn.Module):
    """Feature tokenizer + transformer blocks + a head on the [CLS] token."""

    def __init__(
        self,
        n_numeric: int,
        cardinalities: list[int],
        *,
        d_token: int = 64,
        n_blocks: int = 2,
        n_heads: int = 4,
        ffn_factor: float = 1.5,
        attention_dropout: float = 0.1,
        ffn_dropout: float = 0.1,
        residual_dropout: float = 0.0,
    ):
        super().__init__()
        if d_token % n_heads:
            raise ValueError(f"d_token={d_token} must be divisible by n_heads={n_heads}.")
        self.tokenizer = FeatureTokenizer(n_numeric, cardinalities, d_token)
        d_ffn = max(1, int(round(d_token * ffn_factor)))
        self.blocks = nn.ModuleList(
            TransformerBlock(
                d_token, n_heads, d_ffn, attention_dropout, ffn_dropout, residual_dropout,
                first=(i == 0),
            )
            for i in range(n_blocks)
        )
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, 1))

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(x_num, x_cat)
        for block in self.blocks:
            tokens = block(tokens)
        # The [CLS] token was appended last and is the only one the head reads.
        return self.head(tokens[:, -1]).squeeze(-1)


@dataclass
class FittedFTTransformer:
    """What `train` returns: the network plus the preprocessor fitted with it."""

    network: FTTransformer
    preprocessor: DeepPreprocessor
    best_epoch: int
    history: list[dict[str, float]]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def build_model(n_numeric: int, cardinalities: list[int], **hyperparameters) -> FTTransformer:
    """Construct the network. Every hyperparameter is documented in doc 11 section 3.4."""
    return FTTransformer(n_numeric, cardinalities, **hyperparameters)


def _tensors(preprocessor: DeepPreprocessor, X: pd.DataFrame):
    num, cat = preprocessor.transform(X)
    return torch.from_numpy(num), torch.from_numpy(cat)


def _average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y_true, scores))


def train(
    X_train: pd.DataFrame,
    y_train,
    *,
    numeric: list[str],
    categorical: list[str],
    train_time: pd.Series,
    holdout_months: int = 6,
    max_epochs: int = 30,
    patience: int = 5,
    seed: int = SEED,
    batch_size: int = 1024,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    verbose: bool = False,
    **hyperparameters,
) -> FittedFTTransformer:
    """Fit with early stopping on an internal holdout carved from the end of train.

    `train_time` is the origination date of each row of `X_train`. The last
    `holdout_months` months become the stopping set, so the stopping decision is
    made the same way the model will later be judged - on loans issued after the
    ones it learned from - without reading the validation block that every other
    version is scored on.

    Returns the network, the preprocessor fitted on the *fitting* rows only, the
    epoch that won, and one history record per epoch.
    """
    y = np.asarray(y_train).astype(np.float32).ravel()
    times = pd.Series(pd.to_datetime(train_time)).reset_index(drop=True)
    if len(times) != len(X_train):
        raise ValueError("train_time must have one entry per training row.")

    cutoff = times.max() - pd.DateOffset(months=holdout_months)
    stop_mask = (times > cutoff).to_numpy()
    fit_mask = ~stop_mask
    if not fit_mask.any() or not stop_mask.any():
        raise ValueError(
            f"holdout_months={holdout_months} leaves an empty side: "
            f"{int(fit_mask.sum())} fitting rows, {int(stop_mask.sum())} stopping rows."
        )
    if len(np.unique(y[stop_mask])) < 2:
        raise ValueError("The early-stopping holdout contains a single class.")

    X_fit, X_stop = X_train.iloc[fit_mask], X_train.iloc[stop_mask]
    y_fit, y_stop = y[fit_mask], y[stop_mask]

    # Fitted on the fitting rows only - not on the stopping holdout, which the
    # model is scored against every epoch.
    preprocessor = DeepPreprocessor(list(numeric), list(categorical)).fit(X_fit)
    num_fit, cat_fit = _tensors(preprocessor, X_fit)
    num_stop, cat_stop = _tensors(preprocessor, X_stop)
    target_fit = torch.from_numpy(y_fit)

    torch.manual_seed(seed)
    network = build_model(len(numeric), preprocessor.cardinalities(), **hyperparameters)
    # The paper applies "0.0 for Feature Tokenizer, LayerNorm and biases".
    # Decaying a normalisation gain or an embedding pulls it toward zero for no
    # regularisation benefit, so the split is principled rather than cosmetic.
    decayed, undecayed = [], []
    for name, parameter in network.named_parameters():
        exempt = name.startswith("tokenizer.") or "norm" in name or name.endswith(".bias")
        (undecayed if exempt else decayed).append(parameter)
    optimiser = torch.optim.AdamW(
        [
            {"params": decayed, "weight_decay": weight_decay},
            {"params": undecayed, "weight_decay": 0.0},
        ],
        lr=learning_rate,
    )
    # Plain BCE on the logit. No positive-class reweighting: every other family
    # in this project leaves the intercept alone so the probabilities stay
    # comparable, and imbalance is handled in the metric (src/models/classical.py).
    criterion = nn.BCEWithLogitsLoss()

    generator = torch.Generator().manual_seed(seed)
    n_fit = len(y_fit)
    best = {"ap": -np.inf, "epoch": -1, "state": None}
    history: list[dict[str, float]] = []
    started = time.perf_counter()

    for epoch in range(max_epochs):
        network.train()
        order = torch.randperm(n_fit, generator=generator)
        total_loss = 0.0
        for start in range(0, n_fit, batch_size):
            batch = order[start : start + batch_size]
            optimiser.zero_grad(set_to_none=True)
            logits = network(num_fit[batch], cat_fit[batch])
            loss = criterion(logits, target_fit[batch])
            loss.backward()
            # The paper trains without clipping; it is kept here because a
            # single exploding batch on 4 CPU threads costs an entire run.
            nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimiser.step()
            total_loss += float(loss.detach()) * len(batch)

        network.eval()
        with torch.no_grad():
            scores = torch.sigmoid(network(num_stop, cat_stop)).numpy()
        ap = _average_precision(y_stop, scores)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / n_fit,
                "holdout_ap": ap,
                "seconds": time.perf_counter() - started,
            }
        )
        if verbose:
            print(f"    epoch {epoch:>3}  loss {total_loss / n_fit:.5f}  holdout AP {ap:.4f}")

        if ap > best["ap"]:
            best = {
                "ap": ap,
                "epoch": epoch,
                "state": {k: v.detach().clone() for k, v in network.state_dict().items()},
            }
        elif epoch - best["epoch"] >= patience:
            break

    if best["state"] is not None:
        network.load_state_dict(best["state"])
    network.eval()
    return FittedFTTransformer(network, preprocessor, int(best["epoch"]), history)


def predict_proba(model: FittedFTTransformer, X: pd.DataFrame, *, batch_size: int = 8192) -> np.ndarray:
    """Probability of the positive class, batched so a large frame fits in memory."""
    num, cat = _tensors(model.preprocessor, X)
    model.network.eval()
    out = np.empty(len(X), dtype=float)
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            stop = min(start + batch_size, len(X))
            logits = model.network(num[start:stop], cat[start:stop])
            out[start:stop] = torch.sigmoid(logits).numpy()
    return out
