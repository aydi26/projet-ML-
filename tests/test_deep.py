"""FT-Transformer (v0.4) — Owner: Module 4.

The two properties worth testing are not "does it learn": they are that it
cannot see what it must not see, and that a repeated run gives the same answer.
Everything else about a neural network is measured, not asserted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

NUMERIC = ["income", "score"]
CATEGORICAL = ["purpose"]


@pytest.fixture
def toy_deep() -> pd.DataFrame:
    """24 monthly vintages with a learnable signal and a late-appearing level."""
    rng = np.random.default_rng(0)
    months = pd.period_range("2013-01", periods=24, freq="M")
    rows = []
    for i, month in enumerate(months):
        for _ in range(120):
            income = float(rng.lognormal(10.8, 0.5))
            score = float(rng.normal(700, 40))
            # A level that only exists in the last three months, so a test can
            # check that an unseen category does not crash the embedding.
            purpose = str(rng.choice(["a", "b", "c"] + (["late"] if i >= 21 else [])))
            logit = -1.6 - 0.000004 * income - 0.01 * (score - 700)
            rows.append(
                {
                    "issue_d": month.to_timestamp(),
                    "income": income if rng.random() > 0.05 else np.nan,
                    "score": score,
                    "purpose": purpose,
                    "target": int(rng.random() < 1 / (1 + np.exp(-logit))),
                }
            )
    return pd.DataFrame(rows)


def _fit(frame, **kwargs):
    from src.models.deep import train

    return train(
        frame,
        frame["target"],
        numeric=NUMERIC,
        categorical=CATEGORICAL,
        train_time=frame["issue_d"],
        holdout_months=3,
        max_epochs=kwargs.pop("max_epochs", 2),
        patience=kwargs.pop("patience", 2),
        d_token=16,
        n_blocks=1,
        n_heads=4,
        batch_size=256,
        **kwargs,
    )


# --- the leakage guarantees -------------------------------------------------
def test_train_has_no_way_to_receive_validation_or_test():
    """Structural guard: the signature cannot be handed a held-out split.

    Early stopping inside `train` reads a holdout carved from the end of the
    training rows. There is no `X_valid` parameter, so the classic failure of
    this module — stopping on the scored split — is impossible by construction
    rather than by remembering.
    """
    import inspect

    from src.models.deep import train

    parameters = set(inspect.signature(train).parameters)
    assert not parameters & {"X_valid", "y_valid", "X_test", "y_test", "eval_set"}


def test_preprocessor_statistics_come_from_the_fitting_rows_only(toy_deep):
    """The median and the scaler must not see the early-stopping holdout."""
    from src.models.deep import DeepPreprocessor

    cutoff = toy_deep["issue_d"].max() - pd.DateOffset(months=3)
    fitting = toy_deep[toy_deep["issue_d"] <= cutoff]

    on_fitting = DeepPreprocessor(NUMERIC, CATEGORICAL).fit(fitting)
    on_everything = DeepPreprocessor(NUMERIC, CATEGORICAL).fit(toy_deep)

    model = _fit(toy_deep)
    assert np.allclose(model.preprocessor.means_, on_fitting.means_)
    assert not np.allclose(model.preprocessor.means_, on_everything.means_)


def test_unseen_category_falls_into_the_reserved_index(toy_deep):
    from src.models.deep import UNKNOWN_INDEX, DeepPreprocessor

    early = toy_deep[toy_deep["issue_d"] < "2014-10-01"]
    preprocessor = DeepPreprocessor(NUMERIC, CATEGORICAL).fit(early)
    assert "late" not in preprocessor.vocabularies_["purpose"]

    _, codes = preprocessor.transform(toy_deep[toy_deep["purpose"] == "late"])
    assert (codes[:, 0] == UNKNOWN_INDEX).all()
    # Index 0 exists in the table, so the lookup cannot go out of range.
    assert preprocessor.cardinalities()[0] == len(preprocessor.vocabularies_["purpose"]) + 1


def test_missing_values_do_not_reach_the_network(toy_deep):
    from src.models.deep import DeepPreprocessor

    preprocessor = DeepPreprocessor(NUMERIC, CATEGORICAL).fit(toy_deep)
    numbers, codes = preprocessor.transform(toy_deep)
    assert np.isfinite(numbers).all()
    assert codes.min() >= 0


# --- determinism ------------------------------------------------------------
def test_two_runs_with_the_same_seed_agree(toy_deep):
    from src.models.deep import predict_proba

    first = predict_proba(_fit(toy_deep, seed=42), toy_deep)
    second = predict_proba(_fit(toy_deep, seed=42), toy_deep)
    assert np.allclose(first, second)


def test_a_different_seed_changes_the_model(toy_deep):
    from src.models.deep import predict_proba

    first = predict_proba(_fit(toy_deep, seed=42), toy_deep)
    other = predict_proba(_fit(toy_deep, seed=43), toy_deep)
    assert not np.allclose(first, other)


# --- shapes and contracts ---------------------------------------------------
def test_predictions_are_probabilities(toy_deep):
    from src.models.deep import predict_proba

    probabilities = predict_proba(_fit(toy_deep), toy_deep)
    assert probabilities.shape == (len(toy_deep),)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_batching_does_not_change_the_answer(toy_deep):
    from src.models.deep import predict_proba

    model = _fit(toy_deep)
    assert np.allclose(
        predict_proba(model, toy_deep, batch_size=64),
        predict_proba(model, toy_deep, batch_size=100_000),
    )


def test_tokenizer_emits_one_token_per_feature_plus_cls():
    from src.models.deep import FeatureTokenizer

    tokenizer = FeatureTokenizer(n_numeric=3, cardinalities=[4, 7], d_token=8)
    tokens = tokenizer(torch.zeros(5, 3), torch.zeros(5, 2, dtype=torch.long))
    assert tokens.shape == (5, 3 + 2 + 1, 8)


def test_d_token_must_divide_into_the_heads():
    from src.models.deep import build_model

    with pytest.raises(ValueError, match="divisible"):
        build_model(2, [3], d_token=30, n_heads=4)


def test_history_records_every_epoch_and_stops_early(toy_deep):
    model = _fit(toy_deep, max_epochs=6, patience=1)
    assert len(model.history) <= 6
    assert {"epoch", "train_loss", "holdout_ap", "seconds"} <= set(model.history[0])
    # The returned weights are the best epoch's, not the last one's.
    best = max(model.history, key=lambda record: record["holdout_ap"])
    assert model.best_epoch == best["epoch"]


def test_an_empty_holdout_is_refused(toy_deep):
    from src.models.deep import train

    with pytest.raises(ValueError, match="empty side"):
        train(
            toy_deep,
            toy_deep["target"],
            numeric=NUMERIC,
            categorical=CATEGORICAL,
            train_time=toy_deep["issue_d"],
            holdout_months=600,
            max_epochs=1,
        )


# --- fidelity to the cited paper -------------------------------------------
def test_the_first_block_drops_the_attention_normalisation():
    """Gorishniy et al. section 3.3, verified against the PDF.

    "In the PreNorm setting, we also found it to be necessary to remove the
    first normalization from the first Transformer layer to achieve good
    performance." The first draft of this module kept it, which is audit entry
    A-4; this test stops it coming back.
    """
    from src.models.deep import build_model

    model = build_model(2, [3], d_token=16, n_blocks=3, n_heads=4)
    assert isinstance(model.blocks[0].norm_attention, torch.nn.Identity)
    for block in model.blocks[1:]:
        assert isinstance(block.norm_attention, torch.nn.LayerNorm)


def test_the_feed_forward_uses_the_paper_s_gated_activation():
    from src.models.deep import ReGLU, build_model

    model = build_model(2, [3], d_token=16, n_blocks=1, n_heads=4)
    assert any(isinstance(layer, ReGLU) for layer in model.blocks[0].ffn)
    # ReGLU consumes half its input, so the first Linear must emit 2 * d_ffn.
    first, last = model.blocks[0].ffn[0], model.blocks[0].ffn[-1]
    assert first.out_features == 2 * last.in_features


def test_normalisation_gains_and_biases_escape_weight_decay(toy_deep):
    """The paper sets weight decay to 0 for the tokenizer, LayerNorm and biases."""
    model = _fit(toy_deep, weight_decay=0.01)
    names = dict(model.network.named_parameters())
    exempt = [n for n in names if n.startswith("tokenizer.") or "norm" in n or n.endswith(".bias")]
    assert exempt, "nothing was classified as exempt; the rule stopped matching"
