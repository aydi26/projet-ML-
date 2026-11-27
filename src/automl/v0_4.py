"""AutoML v0.4 - Out-of-course algorithm. Step 3.6-3.8. Owner: M4.

    Limitation of v0.3 that motivated this version (docs/10_LIMITATIONS_LOG.md):
    L3.1  the members of the ensemble make the same errors - out-of-fold error
          correlation 0.995 to 0.9996 - so there was nothing for a combination
          to cancel, and v0.3 landed below the single LightGBM it combined.
          "A member that errs elsewhere is the only way an ensemble can help",
          and a fourth tree would not be that member. v0.4 is a model of a
          different family: attention over feature tokens instead of axis
          aligned splits.

    Algorithm      FT-Transformer (Gorishniy et al., NeurIPS 2021), implemented
                   in src/models/deep.py. Card: docs/11_ALGORITHM_CARD_DL.md
    Search         30 Optuna trials, the same count as every other version
    Reference      LightGBM v0.2 on the same feature set and seed, plus the
                   three project references (baseline, grade, int_rate)

The search budget needs its own paragraph, because this version is the one
where the equal-budget rule of doc 07 section 2.1 strains.

A trial of v0.1 or v0.2 is four fits of a model that takes seconds. A full fit
of this one takes about 240 s per epoch on the 306,462-row training block with
four CPU threads, so 30 trials x 4 folds x 10 epochs would be several days. The
count of trials is kept identical - the rule as written - and the cost of a
trial is cut instead, in three declared ways:

  1. a trial fits on a random subsample of SEARCH_ROWS rows from the training
     window, not on all of it;
  2. a trial runs at most SEARCH_EPOCHS epochs, against MAX_EPOCHS for the refit;
  3. a trial is scored on ONE forward-chained window - the most recent, the one
     closest to how the model will be used - not on four.

The configuration that wins is then refitted on the whole training block at the
full epoch budget, and every number reported for v0.4 comes from that refit.
The effect of all three is to give v0.4 a *weaker* search than v0.1-v0.3, never
a stronger one, so the comparison cannot be inflated by this deviation. It is
recorded in docs/10 as a limitation of this version.

One more deviation, for the same reason: the search runs once per feature set,
under the first seed, and the other seeds reuse its configuration. The three
seeds therefore vary the initialisation, the batch order and the refit, but not
the search, which makes v0.4's seed-to-seed spread an underestimate of what a
full re-search would give. v0.1-v0.3 re-search per seed.

Results and the limitations THIS version introduces go in
docs/10_LIMITATIONS_LOG.md.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import optuna
import pandas as pd

from src.automl.experiment import SEEDS, compare_to_references, record_version
from src.automl.pipeline import _suggest
from src.evaluation.metrics import _metric_fn, bootstrap_ci, evaluate
from src.models import deep
from src.utils.io import load_predictions, load_results, save_results

VERSION = "v0_4"
MODELS = ["ft_transformer"]
PREDECESSOR = ("v0_2", "lightgbm", "20261126")

# --- the trial budget, declared rather than discovered ----------------------
SEARCH_ROWS = 40_000      # rows a trial fits on, sampled from the fold's window
SEARCH_EPOCHS = 4         # epochs a trial may use
SEARCH_PATIENCE = 2
MAX_EPOCHS = 15           # epochs the refit may use
PATIENCE = 3
HOLDOUT_MONTHS = 6        # early-stopping window, carved by date from the end

# Capacity is bounded on purpose: d_token 128 with three blocks is roughly
# eight times the cost of the smallest configuration and the search would spend
# its whole budget there. The paper's own ablation finds the gain from depth on
# datasets this size to be small.
SEARCH_SPACE: dict[str, tuple] = {
    "d_token": ("cat", [32, 64]),
    "n_blocks": ("int", 1, 2),
    "ffn_factor": ("float", 1.0, 2.0),
    "attention_dropout": ("float", 0.0, 0.3),
    "ffn_dropout": ("float", 0.0, 0.3),
    "residual_dropout": ("float", 0.0, 0.2),
    "learning_rate": ("float", 1e-4, 5e-3, "log"),
    "weight_decay": ("float", 1e-6, 1e-3, "log"),
    "batch_size": ("cat", [512, 1024]),
}
# n_heads is fixed at 4 rather than searched: it must divide d_token, and a
# conditional search space is harder to defend than a constant.
N_HEADS = 4

ARCHITECTURE_KEYS = (
    "d_token", "n_blocks", "ffn_factor",
    "attention_dropout", "ffn_dropout", "residual_dropout",
)


def _split_params(params: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate what builds the network from what drives the optimiser."""
    architecture = {k: params[k] for k in ARCHITECTURE_KEYS if k in params}
    architecture["n_heads"] = N_HEADS
    training = {k: params[k] for k in ("learning_rate", "weight_decay", "batch_size") if k in params}
    return architecture, training


def _fit_and_score(
    X_fit, y_fit, time_fit, X_score, y_score, *,
    columns, params, seed, max_epochs, patience, metric, verbose: bool = False,
):
    """One fit at a stated budget, scored on rows the fit never saw.

    `verbose` is on for the refit and off for the 30 search trials: a refit on
    the full training block runs for twenty minutes without printing anything
    otherwise, which makes "still training" and "hung" look identical in a log.
    """
    numeric, categorical = columns
    architecture, training = _split_params(params)
    model = deep.train(
        X_fit,
        y_fit,
        numeric=numeric,
        categorical=categorical,
        train_time=time_fit,
        holdout_months=HOLDOUT_MONTHS,
        max_epochs=max_epochs,
        patience=patience,
        seed=seed,
        verbose=verbose,
        **architecture,
        **training,
    )
    scores = deep.predict_proba(model, X_score)
    return model, scores, float(metric(np.asarray(y_score), scores))


def _search_rid(feature_set: str, date: str) -> str:
    return f"{VERSION}__search-{feature_set}__{date}"


def search(X_train, y_train, train_time, *, cv, n_trials, seed, columns, feature_set, date,
           metric_name="pr_auc"):
    """30 short trials on the most recent forward-chained window.

    Returns the winning parameters and the per-trial record. The window is the
    last fold of `rolling_origin_folds`: the one whose training months are
    closest to the validation block, so the configuration is chosen under the
    conditions the refit will face.
    """
    metric = _metric_fn(metric_name)
    train_idx, valid_idx = cv[-1]
    rng = np.random.default_rng(seed)
    if len(train_idx) > SEARCH_ROWS:
        train_idx = np.sort(rng.choice(train_idx, SEARCH_ROWS, replace=False))

    X_fit, y_fit = X_train.iloc[train_idx], np.asarray(y_train)[train_idx]
    time_fit = pd.Series(train_time).reset_index(drop=True).iloc[train_idx]
    X_score, y_score = X_train.iloc[valid_idx], np.asarray(y_train)[valid_idx]
    print(
        f"  [search] {n_trials} trials, {len(train_idx):,} fitting rows, "
        f"<= {SEARCH_EPOCHS} epochs, scored on {len(valid_idx):,} rows of the last window"
    )

    trials: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = {name: _suggest(trial, name, spec) for name, spec in SEARCH_SPACE.items()}
        started = time.perf_counter()
        _, _, score = _fit_and_score(
            X_fit, y_fit, time_fit, X_score, y_score,
            columns=columns, params=params, seed=seed,
            max_epochs=SEARCH_EPOCHS, patience=SEARCH_PATIENCE, metric=metric,
        )
        trials.append({"params": params, "score": score, "seconds": round(time.perf_counter() - started, 1)})
        print(f"    trial {len(trials):>2}/{n_trials}  {metric_name} {score:.4f}  "
              f"({trials[-1]['seconds']:.0f}s)  {params['d_token']}d x{params['n_blocks']}")
        return score

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective, n_trials=n_trials)

    record = {
        "feature_set": feature_set,
        "search_seed": seed,
        "best_params": study.best_params,
        "best_score": float(study.best_value),
        "window_score_metric": metric_name,
        "n_trials": n_trials,
        "budget": {
            "search_rows": int(len(train_idx)),
            "search_epochs": SEARCH_EPOCHS,
            "scored_windows": 1,
            "refit_max_epochs": MAX_EPOCHS,
        },
        "trials": trials,
    }
    save_results(record, _search_rid(feature_set, date))
    return study.best_params, record


def run(
    X_train,
    y_train,
    X_valid,
    y_valid,
    *,
    cv,
    n_trials: int,
    seed: int,
    columns: tuple[list[str], list[str]],
    feature_set: str,
    references: dict,
    date: str,
    train_time=None,
    overwrite: bool = False,
) -> dict[str, dict[str, Any]]:
    """Search (first seed only), refit on the whole training block, score validation.

    `train_time` is the origination date of each training row. v0.4 is the only
    version that needs it: the early-stopping holdout is carved by date from
    the end of the training block, and `X_train` holds feature columns only.
    """
    numeric, categorical = columns
    if train_time is None:
        raise ValueError(
            "v0.4 needs train_time (the issue_d of each training row) to carve "
            "its early-stopping holdout by date."
        )
    y_train = np.asarray(y_train).astype(int)
    y_valid = np.asarray(y_valid).astype(int)
    metric = _metric_fn("pr_auc")
    started = time.perf_counter()

    # A recorded search is reused whatever the seed. Two reasons, and the
    # second is the one that matters in practice:
    #   * by design, the search runs once per feature set (module docstring);
    #   * by necessity, a 50-minute search should not be repeated because a
    #     refit was interrupted. The search is saved the moment it finishes,
    #     so a restart costs only the fits that had not completed.
    try:
        record = load_results(_search_rid(feature_set, date))
        recorded_trials = len(record["trials"])
        if recorded_trials != n_trials:
            # The record is keyed on feature set and date, not on the budget,
            # so without this a `--trials 50` re-run would quietly reuse a
            # 30-trial search and report 50 in its config.
            raise ValueError(
                f"The recorded search for {feature_set!r} on {date} has "
                f"{recorded_trials} trials but {n_trials} were requested. Use a "
                f"new --date to search again at the new budget, or pass "
                f"--trials {recorded_trials} to reuse this one."
            )
        best_params = record["best_params"]
        print(f"  [search] reusing the recorded seed-{record['search_seed']} search, "
              f"{recorded_trials} trials "
              f"(best window {record['window_score_metric']} {record['best_score']:.4f})")
    except FileNotFoundError:
        if seed != SEEDS[0]:
            raise RuntimeError(
                f"v0.4 reuses the search of seed {SEEDS[0]}; run that seed first "
                f"for feature set {feature_set!r}."
            ) from None
        best_params, record = search(
            X_train, y_train, train_time, cv=cv, n_trials=n_trials, seed=seed,
            columns=columns, feature_set=feature_set, date=date,
        )

    print(f"  [refit ] full training block, <= {MAX_EPOCHS} epochs, params {best_params}")
    model, p_valid, valid_ap = _fit_and_score(
        X_train, y_train, train_time, X_valid, y_valid,
        columns=columns, params=best_params, seed=seed,
        max_epochs=MAX_EPOCHS, patience=PATIENCE, metric=metric, verbose=True,
    )
    p_train = deep.predict_proba(model, X_train)
    point, lo, hi = bootstrap_ci(y_valid, p_valid, "pr_auc", n_boot=1000, seed=seed)
    print(f"  [refit ] stopped at epoch {model.best_epoch}, validation pr_auc "
          f"{valid_ap:.4f} [{lo:.4f}, {hi:.4f}]")

    version, name, predecessor_date = PREDECESSOR
    refs = {
        **references,
        "v0_2": load_predictions(f"{version}__{name}-{feature_set}__seed{seed}__{predecessor_date}"),
    }

    results = {
        "ft_transformer": {
            "best_params": {**best_params, "n_heads": N_HEADS},
            # One forward-chained window, not four: see the module docstring.
            # Fold scores are not comparable with v0.1-v0.3 (docs/10 L3.3);
            # every reported comparison is on validation.
            "cv_mean": float(record["best_score"]),
            "cv_std": 0.0,
            "cv_folds": [float(record["best_score"])],
            "n_trials": n_trials,
            "n_folds": 1,
            "valid": evaluate(y_valid, p_valid),
            "valid_ci": [point, lo, hi],
            "train_metric": float(metric(y_train, p_train)),
            "seconds": round(time.perf_counter() - started, 1),
            "trials": record["trials"],
            "p_valid": p_valid,
            "extra": {
                "best_epoch": model.best_epoch,
                "history": model.history,
                "budget": record["budget"],
                "search_seed": record["search_seed"],
                "n_numeric": len(numeric),
                "n_categorical": len(categorical),
                "cardinalities": model.preprocessor.cardinalities(),
            },
        }
    }
    results["ft_transformer"]["compare"] = compare_to_references(
        y_valid, p_valid, refs, seed=seed
    )
    record_version(
        results, version=VERSION, feature_set=feature_set, columns=columns, seed=seed,
        n_trials=n_trials, date=date, overwrite=overwrite,
        comparisons={"ft_transformer": results["ft_transformer"]["compare"]},
    )
    return results
