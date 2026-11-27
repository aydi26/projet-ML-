"""AutoML v0.4 wiring — Owner: Module 4.

The expensive part of v0.4 is tested in `tests/test_deep.py` on a toy frame.
What is checked here is the contract with the shared harness: that the search
space can actually be handed to the model, that the declared budget is the one
the code uses, and that the search-reuse branch fails loudly rather than
silently re-searching under a different seed.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

pytest.importorskip("torch")

from src.automl import v0_4  # noqa: E402


def test_every_searched_name_is_accepted_by_the_model():
    """A typo in SEARCH_SPACE would only surface hours into a run."""
    from src.models import deep

    architecture, training = v0_4._split_params(
        {name: 1 for name in v0_4.SEARCH_SPACE}
    )
    model_parameters = set(inspect.signature(deep.FTTransformer.__init__).parameters)
    train_parameters = set(inspect.signature(deep.train).parameters)

    assert set(architecture) <= model_parameters, set(architecture) - model_parameters
    assert set(training) <= train_parameters, set(training) - train_parameters
    # Nothing searched may fall between the two and be silently dropped.
    assert set(v0_4.SEARCH_SPACE) == (set(architecture) | set(training)) - {"n_heads"}


def test_d_token_stays_divisible_by_the_fixed_head_count():
    for d_token in v0_4.SEARCH_SPACE["d_token"][1]:
        assert d_token % v0_4.N_HEADS == 0


def test_the_search_is_cheaper_than_the_refit():
    """The declared deviation must point the way the docstring claims.

    A trial that cost more than a refit would make the equal-budget argument
    the opposite of what is written in the module and in docs/10.
    """
    assert v0_4.SEARCH_EPOCHS < v0_4.MAX_EPOCHS
    assert v0_4.SEARCH_PATIENCE <= v0_4.PATIENCE
    assert v0_4.SEARCH_ROWS < 306_462


def test_run_refuses_to_guess_the_training_dates():
    with pytest.raises(ValueError, match="train_time"):
        v0_4.run(
            None, None, None, None,
            cv=[], n_trials=1, seed=42, columns=([], []),
            feature_set="extended", references={}, date="20261126",
        )


def test_a_later_seed_refuses_to_run_without_the_first_seed_search(tmp_path, monkeypatch):
    """Seeds 43 and 44 reuse the seed-42 search; a missing one must not be silent."""
    import pandas as pd

    monkeypatch.setattr(
        v0_4, "load_results", lambda rid: (_ for _ in ()).throw(FileNotFoundError(rid))
    )
    with pytest.raises(RuntimeError, match="run that seed first"):
        v0_4.run(
            pd.DataFrame({"a": [1.0]}), np.array([0]),
            pd.DataFrame({"a": [1.0]}), np.array([0]),
            cv=[], n_trials=1, seed=v0_4.SEEDS[1], columns=(["a"], []),
            feature_set="extended", references={}, date="20261126",
            train_time=pd.Series(pd.to_datetime(["2013-01-01"])),
        )


def test_the_reused_search_supplies_the_parameters_not_a_new_study(monkeypatch):
    """Under a later seed, `search` must never be called."""
    import pandas as pd

    called = []
    monkeypatch.setattr(v0_4, "search", lambda *a, **k: called.append(1))
    monkeypatch.setattr(
        v0_4, "load_results",
        lambda rid: {
            "best_params": {"d_token": 32, "n_blocks": 1},
            "best_score": 0.2, "search_seed": 42, "window_score_metric": "pr_auc",
            # 30 entries, matching the n_trials asked for below: the reuse
            # branch now refuses a record whose budget differs from the request.
            "trials": [{}] * 30, "budget": {},
        },
    )
    # Stop right after the branch, before any fitting happens.
    monkeypatch.setattr(
        v0_4, "_fit_and_score",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("reached the refit")),
    )
    with pytest.raises(RuntimeError, match="reached the refit"):
        v0_4.run(
            pd.DataFrame({"a": [1.0]}), np.array([0]),
            pd.DataFrame({"a": [1.0]}), np.array([0]),
            cv=[], n_trials=30, seed=v0_4.SEEDS[2], columns=(["a"], []),
            feature_set="extended", references={}, date="20261126",
            train_time=pd.Series(pd.to_datetime(["2013-01-01"])),
        )
    assert not called, "a later seed started its own search"


def test_a_recorded_search_is_refused_when_the_trial_budget_differs(monkeypatch):
    """The record is keyed on feature set and date, not on the budget.

    Without this guard, re-running at `--trials 50` would silently reuse a
    30-trial search and then write 50 into the run config -- a reproducibility
    claim the artefacts would contradict.
    """
    import pandas as pd

    monkeypatch.setattr(
        v0_4, "load_results",
        lambda rid: {
            "best_params": {"d_token": 32, "n_blocks": 1},
            "best_score": 0.2, "search_seed": 42, "window_score_metric": "pr_auc",
            "trials": [{}] * 30, "budget": {},
        },
    )
    with pytest.raises(ValueError, match="30 trials but 50 were requested"):
        v0_4.run(
            pd.DataFrame({"a": [1.0]}), np.array([0]),
            pd.DataFrame({"a": [1.0]}), np.array([0]),
            cv=[], n_trials=50, seed=v0_4.SEEDS[0], columns=(["a"], []),
            feature_set="extended", references={}, date="20261126",
            train_time=pd.Series(pd.to_datetime(["2013-01-01"])),
        )


def test_the_predecessor_is_the_version_it_claims_to_improve_on():
    """v0.4 must compare against v0.2 LightGBM, the best previous model."""
    assert v0_4.PREDECESSOR[:2] == ("v0_2", "lightgbm")
