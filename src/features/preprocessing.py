"""Fitted preprocessing. Owner: Module 1.

CONTRACT: `build_preprocessor` returns an **unfitted** transformer. It must be
placed inside an sklearn Pipeline so that imputers, scalers and encoders are
re-fitted on the training fold only, inside every CV split.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import LEAKY_COLUMNS, SEED
from src.validation.leakage import LeakageError


def build_preprocessor(
    numeric: list[str], categorical: list[str], *, scale: bool = True
) -> ColumnTransformer:
    """Return an UNFITTED ColumnTransformer."""
    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), list(numeric)),
            ("cat", Pipeline(cat_steps), list(categorical)),
        ],
        remainder="drop",
    )


def build_resampling_pipeline(numeric: list[str], categorical: list[str], strategy: str):
    """Preprocessor + resampler, as an imblearn Pipeline."""
    import importlib

    over_sampling = importlib.import_module("imblearn.over_sampling")
    imb_pipeline = importlib.import_module("imblearn.pipeline")
    under_sampling = importlib.import_module("imblearn.under_sampling")
    RandomOverSampler = over_sampling.RandomOverSampler
    SMOTE = over_sampling.SMOTE
    ImbPipeline = imb_pipeline.Pipeline
    RandomUnderSampler = under_sampling.RandomUnderSampler

    samplers = {
        "smote": SMOTE(random_state=SEED),
        "ros": RandomOverSampler(random_state=SEED),
        "rus": RandomUnderSampler(random_state=SEED),
    }
    if strategy not in samplers:
        raise ValueError(f"Unknown resampling strategy '{strategy}'. Choose from {list(samplers)}.")

    return ImbPipeline(
        steps=[
            ("prep", build_preprocessor(numeric, categorical, scale=True)),
            ("resample", samplers[strategy]),
        ]
    )


def make_xy(df, numeric: list[str], categorical: list[str]):
    """Return (X, y) with the leakage guard applied one last time."""
    from src.config import TARGET

    feature_cols = list(numeric) + list(categorical)
    leaked = sorted(set(feature_cols).intersection(LEAKY_COLUMNS))
    if leaked:
        raise LeakageError(f"Leaky columns found in requested features: {leaked}")

    X = df[feature_cols].copy()
    y = df[TARGET].astype(int).copy()
    return X, y