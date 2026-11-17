"""Central configuration.

Every value here is a methodological decision that must be defended in the
report, not a default copied from a tutorial. Keep a one-line reason next to
each one.

Owner: Module 1 (paths, cohort, leakage lists) with Module 2 (split boundaries).
"""

from __future__ import annotations

from pathlib import Path

# --- Paths. Relative to the repo root so the submitted archive runs unchanged
# on the grader's machine (criterion 3, Reproducibility). ---------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_EXTERNAL = ROOT / "data" / "external"

EXPERIMENTS = ROOT / "experiments"
CONFIGS = EXPERIMENTS / "configs"
RESULTS = EXPERIMENTS / "results"

REPORT = ROOT / "report"
FIGURES = REPORT / "figures"

# --- Reproducibility ---------------------------------------------------------
SEED = 42

# --- Dataset -----------------------------------------------------------------
# TODO(M1): fill from docs/00_PROJECT_CHARTER.md section 4.
KAGGLE_DATASET = ""          # e.g. "owner/dataset-slug"
RAW_FILENAME = ""            # e.g. "accepted_2007_to_2018Q4.csv.gz"

# --- Target ------------------------------------------------------------------
# TODO(M1): fill from docs/01_DATA_DICTIONARY.md section 3.
TARGET = "target"
POSITIVE_LABELS: list[str] = []
NEGATIVE_LABELS: list[str] = []

# --- Cohort ------------------------------------------------------------------
# TODO(M1): the row filters, each with its justification in doc 01 section 3.2.
COHORT_FILTERS: dict[str, object] = {}

# --- Temporal split ----------------------------------------------------------
# TODO(M2): boundaries frozen in docs/04_LEARNING_TESTING_PLAN.md section 2.2.
TIME_COLUMN = ""
SPLIT_TRAIN_END = ""
SPLIT_VALID_END = ""

# --- Leakage blacklist -------------------------------------------------------
# Columns recorded AFTER the outcome is known. Build this from the
# `available_at_decision` column of docs/01_DATA_DICTIONARY.md.
# Do NOT let an assistant populate this list: classifying a column is exactly
# the judgement being graded, and it is the one an LLM gets wrong.
LEAKY_COLUMNS: list[str] = []  # TODO(M1)

# Columns used to build the label or the split: dropped from features, but not
# "leaky" in the modelling sense.
META_COLUMNS: list[str] = []   # TODO(M1)

# Available at decision time, but using them is a modelling choice to argue.
# See docs/01_DATA_DICTIONARY.md section 5.
GREY_ZONE_COLUMNS: list[str] = []  # TODO(M1)
