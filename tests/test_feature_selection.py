"""Filter / wrapper / embedded feature selection inside the pipeline. Owner: Module 3."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import SelectKBest, f_classif

from src.automl.feature_selection import candidates, compare_selection, selected_columns, with_selector
from src.automl.pipeline import cross_validate
from src.models.classical import build_model

FOLDS = [
    (np.arange(0, 600), np.arange(600, 900)),
    (np.arange(0, 900), np.arange(900, 1200)),
    (np.arange(0, 1200), np.arange(1200, 1500)),
]


@pytest.fixture
def frame():
    """Two informative inputs, eight pure-noise inputs and one categorical."""
    rng = np.random.default_rng(5)
    n = 1_500
    df = pd.DataFrame({f"noise_{j}": rng.normal(size=n) for j in range(8)})
    df["fico"] = rng.normal(size=n)
    df["dti"] = rng.normal(size=n)
    df["purpose"] = rng.choice(["debt", "card", "car"], n)
    y = ((-1.5 * df["fico"] + 1.0 * df["dti"] + rng.normal(size=n)) > 1.0).astype(int).to_numpy()
    numeric = [c for c in df.columns if c != "purpose"]
    return df, y, numeric, ["purpose"]


class _RecordingKBest(SelectKBest):
    """SelectKBest that records how many rows each fit saw."""

    seen: list[int] = []

    def fit(self, X, y=None):
        type(self).seen.append(len(X))
        return super().fit(X, y)


def test_selection_is_refitted_on_each_fold_training_rows_only(frame):
    """The LAB 4 Q5 trap: a selector fitted before CV would see the scored rows."""
    df, y, num, cat = frame
    _RecordingKBest.seen = []
    model = with_selector(build_model("logreg", num, cat, seed=0), _RecordingKBest(f_classif, k=3))
    cross_validate(model, df, y, FOLDS, metric="pr_auc")
    assert _RecordingKBest.seen == [600, 900, 1200]


def test_selector_sits_between_decorrelation_and_classifier(frame):
    df, y, num, cat = frame
    model = with_selector(build_model("logreg", num, cat, seed=0), SelectKBest(f_classif, k=3))
    assert [name for name, _ in model.steps] == ["preprocessor", "decorrelate", "select", "classifier"]
    assert with_selector(build_model("logreg", num, cat, seed=0), None).steps[-1][0] == "classifier"


def test_every_family_is_represented():
    methods = {m for m, _, _ in candidates(0)}
    assert methods == {"none", "filter", "wrapper", "embedded"}


def test_compare_selection_names_the_kept_columns(frame):
    df, y, num, cat = frame
    out = compare_selection(df, y, cv=FOLDS, numeric=num, categorical=cat, seed=0, C=1.0)
    table = out["table"]
    assert "none" in set(table["method"])
    assert table["cv_mean"].dropna().is_monotonic_decreasing
    # Unscored rows (a selector that keeps no column) are listed last, with a note.
    empty = table.loc[table["n_columns"] == 0]
    assert empty["cv_mean"].isna().all() and (empty.index > table["cv_mean"].notna().sum() - 1).all()
    assert (empty["note"] == "selects no column in at least one fold").all()
    ref = table.loc[table["method"] == "none"].iloc[0]
    assert ref["n_columns"] == out["n_columns"] and ref["dropped"] == []
    # k=5 filter keeps the two informative inputs and drops at least some noise.
    k5 = out["fitted"]["filter k=5"]
    kept = selected_columns(k5)
    assert len(kept) == 5
    assert any("fico" in c for c in kept) and any("dti" in c for c in kept)
    # Configurations that would keep every column are skipped, not duplicated.
    assert all(n < out["n_columns"] for n in table.loc[table["method"] != "none", "n_columns"]) or out["skipped"]


def test_strong_l1_drops_noise_columns(frame):
    df, y, num, cat = frame
    out = compare_selection(df, y, cv=FOLDS, numeric=num, categorical=cat, seed=0, C=1.0)
    row = out["table"].set_index(["method", "setting"]).loc[("embedded", "C=0.01")]
    assert row["n_columns"] < out["n_columns"]
    assert sum("noise" in c for c in row["dropped"]) >= 4
