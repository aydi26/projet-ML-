"""Score the held-out test block. Once. Owner: Module 4.

    python scripts/run_final_test.py --dry-run     # rehearse on validation
    python scripts/run_final_test.py --confirm     # the single test scoring

`docs/04_LEARNING_TESTING_PLAN.md` section 2.2 reserves the test block to be
"scored once, after every selection decision is frozen. If you look at it and
then change anything, it has become a validation set and you must say so in the
report." This script is the only place in the repository that reads it, and it
refuses to without `--confirm`.

`--dry-run` executes exactly the same path against the validation block. It is
there so the single test scoring is not also the first time the code runs: a
crash, a missing recorded run or a mis-specified model would otherwise be
discovered at the one moment it cannot be undone.

What is frozen before this runs, and read from the record rather than retyped:

  * which model represents each version - taken from that version's
    `summary-<feature_set>` CSV, the winner on mean validation average precision;
  * its hyperparameters - taken from that model's recorded seed-42 run.

Everything is refitted on the training block alone, exactly as the recorded
runs were. Refitting on train + validation would very likely score higher, but
it would be a different model from the one every reported validation number
describes, and the comparison is the point.

Seeds: the test is scored once per model under the project seed, 42. The three
seed repetition stays a validation-level robustness check (docs/07 section 2.3)
- repeating the test scoring under three seeds would be three looks at the test
block, which is what the protocol forbids.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Deliberately NOT load_experiment_data: it drops the test block at load, which
# is right for every other entry point and wrong for this one. This script
# builds its blocks from the cohort directly, so the test rows are present on
# purpose and in exactly one place.
from src.automl.experiment import feature_columns  # noqa: E402
from src.config import RESULTS, SEED  # noqa: E402
from src.data.cohort import load_cohort  # noqa: E402
from src.evaluation.metrics import bootstrap_ci, compare, evaluate  # noqa: E402
from src.features.engineering import engineer_features  # noqa: E402
from src.features.preprocessing import make_xy  # noqa: E402
from src.models import classical, deep  # noqa: E402
from src.models.baseline import build_baseline  # noqa: E402
from src.models.ensemble import build_combiner, out_of_fold_predictions  # noqa: E402
from src.utils.io import load_results  # noqa: E402
from src.utils.seeds import set_all_seeds  # noqa: E402
from src.validation.leakage import assert_no_leaky_columns, assert_temporal_order  # noqa: E402
from src.validation.splits import add_split_column, rolling_origin_folds, train_frame  # noqa: E402

# Members of the v0.3 stacking, with the version whose run holds their
# hyperparameters. Mirrors src/automl/v0_3.py::MEMBERS.
V0_3_MEMBERS = {"logreg": "v0_1", "random_forest": "v0_2", "lightgbm": "v0_2"}


def _rid(version, model, feature_set, seed, date):
    return f"{version}__{model}-{feature_set}__seed{seed}__{date}"


def _positive(estimator, X) -> np.ndarray:
    classes = list(estimator.classes_)
    return np.asarray(estimator.predict_proba(X))[:, classes.index(1)]


def _min_max(values: pd.Series) -> np.ndarray:
    raw = values.to_numpy(dtype=float)
    return (raw - raw.min()) / (raw.max() - raw.min())


def frozen_selection(version: str, feature_set: str, date: str) -> str:
    """The model that represents a version: its winner on validation.

    Read from the recorded summary rather than named here, so the selection
    cannot drift between what was reported and what is scored.
    """
    path = RESULTS / f"{version}__summary-{feature_set}__{date}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} is missing: run `scripts/run_automl.py --version {version}` first."
        )
    summary = pd.read_csv(path)
    winner = summary.loc[summary["valid_ap_mean"].idxmax()]
    return str(winner["model"])


def build_fitted(version, model_name, columns, frames, dates, *, date, feature_set, seed):
    """Refit the frozen model on the training block and return its scorer."""
    numeric, categorical = columns
    X_train, y_train = make_xy(frames["train"], numeric, categorical)

    if version == "baseline":
        estimator = build_baseline(numeric, categorical, y_train).fit(X_train, y_train)
        return lambda X: _positive(estimator, X)

    if version in ("v0_1", "v0_2"):
        params = load_results(_rid(version, model_name, feature_set, seed, date))["best_params"]
        estimator = classical.build_model(
            model_name, numeric, categorical, seed=seed, **params
        ).fit(X_train, y_train)
        return lambda X: _positive(estimator, X)

    if version == "v0_3":
        # Rebuilt the way v0_3.run does it: members predict out of fold to fit
        # the combiner, then are refitted on the whole training block to score.
        folds = rolling_origin_folds(frames["tagged"])
        oof, fitted = {}, {}
        rows = None
        for member, member_version in V0_3_MEMBERS.items():
            params = load_results(
                _rid(member_version, member, feature_set, seed, date)
            )["best_params"]
            estimator = classical.build_model(
                member, numeric, categorical, seed=seed, **params
            )
            member_rows, _, p = out_of_fold_predictions(estimator, X_train, y_train, folds)
            if rows is not None and not np.array_equal(member_rows, rows):
                raise RuntimeError("Members were predicted on different rows.")
            rows, oof[member] = member_rows, p
            fitted[member] = classical.build_model(
                member, numeric, categorical, seed=seed, **params
            ).fit(X_train, y_train)
        names = list(V0_3_MEMBERS)
        combiner = build_combiner(model_name).fit(
            np.column_stack([oof[n] for n in names]), np.asarray(y_train)[rows]
        )
        return lambda X: combiner.predict_proba(
            np.column_stack([_positive(fitted[n], X) for n in names])
        )

    if version == "v0_4":
        params = dict(load_results(_rid(version, model_name, feature_set, seed, date))["best_params"])
        params.pop("n_heads", None)
        architecture = {k: params[k] for k in (
            "d_token", "n_blocks", "ffn_factor",
            "attention_dropout", "ffn_dropout", "residual_dropout") if k in params}
        from src.automl.v0_4 import HOLDOUT_MONTHS, MAX_EPOCHS, N_HEADS, PATIENCE

        model = deep.train(
            X_train, y_train,
            numeric=numeric, categorical=categorical,
            train_time=dates["train"],
            holdout_months=HOLDOUT_MONTHS, max_epochs=MAX_EPOCHS, patience=PATIENCE,
            seed=seed, n_heads=N_HEADS, **architecture,
            **{k: params[k] for k in ("learning_rate", "weight_decay", "batch_size") if k in params},
        )
        return lambda X: deep.predict_proba(model, X)

    raise ValueError(f"Unknown version {version!r}.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true",
                      help="rehearse the whole path against the validation block")
    mode.add_argument("--confirm", action="store_true",
                      help="read the test block and score it. Once.")
    ap.add_argument("--feature-sets", nargs="+", default=["extended", "approved"])
    ap.add_argument("--versions", nargs="+",
                    default=["baseline", "v0_1", "v0_2", "v0_3", "v0_4"],
                    help="restrict the comparison; used by --dry-run to rehearse "
                         "before every version has been recorded")
    ap.add_argument("--runs-date", default="20261126",
                    help="date field of the recorded v0.1-v0.3 runs")
    ap.add_argument("--v0-4-date", default="20261127",
                    help="date field of the recorded v0.4 runs")
    ap.add_argument("--date", default=dt.date.today().strftime("%Y%m%d"))
    args = ap.parse_args()

    block = "valid" if args.dry_run else "test"
    set_all_seeds(SEED)

    print(f"{'REHEARSAL on validation' if args.dry_run else 'FINAL SCORING on the TEST block'}")
    if args.confirm:
        print("This is the single scoring reserved by docs/04 section 2.2.\n")

    tagged = add_split_column(engineer_features(load_cohort()))
    frames = {
        "tagged": tagged,
        "train": train_frame(tagged),
        "valid": tagged.loc[tagged["split"] == "valid"],
        "test": tagged.loc[tagged["split"] == "test"],
    }
    assert_temporal_order(
        frames["train"]["issue_d"], frames["valid"]["issue_d"], frames["test"]["issue_d"]
    )
    target = frames[block]
    dates = {"train": frames["train"]["issue_d"]}
    print(f"train {len(frames['train']):,} | scoring {block} {len(target):,} rows, "
          f"{target['target'].mean():.4f} positive\n")

    out: dict[str, object] = {
        "block": block, "date": args.date, "seed": SEED,
        "n_rows": int(len(target)), "prevalence": float(target["target"].mean()),
        "feature_sets": {},
    }

    for feature_set in args.feature_sets:
        print(f"=== feature set: {feature_set}")
        columns = feature_columns(feature_set, frames["train"])
        assert_no_leaky_columns(target[columns[0] + columns[1]], context=f"{block} features")
        X_target, y_target = make_xy(target, *columns)
        scores: dict[str, np.ndarray] = {}

        # The lender's own assessment: fixed columns, nothing fitted.
        for name, series in (("grade", target["grade"]), ("int_rate", target["int_rate"])):
            order = {g: i for i, g in enumerate(sorted(frames["train"]["grade"].dropna().unique()))}
            values = series.map(order) if name == "grade" else series
            scores[f"lc_{name}"] = _min_max(values)

        plan = [("baseline", "logreg")] if "baseline" in args.versions else []
        plan += [
            (version, frozen_selection(
                version, feature_set,
                args.v0_4_date if version == "v0_4" else args.runs_date))
            for version in ("v0_1", "v0_2", "v0_3", "v0_4") if version in args.versions
        ]
        for version, model_name in plan:
            started = time.perf_counter()
            # The baseline is defined on the approved features whatever the
            # sensitivity column says: it is the week-2 reference, not a variant.
            cols = feature_columns("approved", frames["train"]) if version == "baseline" else columns
            predict = build_fitted(
                version, model_name, cols, frames, dates,
                date=args.v0_4_date if version == "v0_4" else args.runs_date,
                feature_set="approved" if version == "baseline" else feature_set,
                seed=SEED,
            )
            X_for_model, _ = make_xy(target, *cols)
            scores[version] = predict(X_for_model)
            print(f"  {version:<9} {model_name:<16} fitted and scored in "
                  f"{time.perf_counter() - started:>6.1f}s")

        rows = {}
        for name, p in scores.items():
            metrics = evaluate(y_target, p)
            point, lo, hi = bootstrap_ci(y_target, p, "pr_auc", n_boot=1000, seed=SEED)
            metrics["pr_auc_ci"] = [point, lo, hi]
            rows[name] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in metrics.items()}
            if name.startswith("lc_"):
                rows[name]["note"] = (
                    "min-max rescaled ordering, not a probability: ranking metrics "
                    "only, brier and ece carry no probabilistic meaning"
                )

        # Every paired difference that the report needs, on the same rows.
        pairs = {}
        for a, b in (("v0_4", "v0_2"), ("v0_4", "v0_3"), ("v0_4", "baseline"),
                     ("v0_4", "lc_int_rate"), ("v0_2", "baseline"), ("v0_2", "lc_int_rate"),
                     ("v0_2", "lc_grade"), ("v0_3", "v0_2"), ("baseline", "lc_grade")):
            if a in scores and b in scores:
                pairs[f"{a}_vs_{b}"] = compare(
                    y_target, scores[a], scores[b], metric="pr_auc", n_boot=1000, seed=SEED
                )

        out["feature_sets"][feature_set] = {"models": rows, "pairs": pairs}

        table = pd.DataFrame(
            [{"model": n, "pr_auc": r["pr_auc"], "ci_low": r["pr_auc_ci"][1],
              "ci_high": r["pr_auc_ci"][2], "roc_auc": r["roc_auc"],
              "brier": r["brier"], "ece": r["ece"]} for n, r in rows.items()]
        ).sort_values("pr_auc", ascending=False)
        # grade and int_rate are min-max rescaled orderings, not probabilities
        # (`src/automl/experiment.py::reference_scores`). Their Brier and ECE are
        # arithmetic on a scale with no probabilistic meaning, and printing them
        # beside the models' invites quoting "the lender's ECE is 0.115".
        reference = table["model"].str.startswith("lc_")
        table.loc[reference, ["brier", "ece"]] = np.nan
        print("\n" + table.round(4).to_string(index=False) + "\n")
        for name, c in pairs.items():
            verdict = "differs" if c["excludes_zero"] else "no detectable difference"
            print(f"  {name:<26} {c['difference']:+.4f} "
                  f"[{c['lower']:+.4f}, {c['upper']:+.4f}]  {verdict}")
        print()

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"final_{block}__{args.date}.json"
    path.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)}")
    if args.confirm:
        print("\nThe test block has now been scored. Changing anything and "
              "scoring again would make it a validation set, and the report "
              "would have to say so.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
