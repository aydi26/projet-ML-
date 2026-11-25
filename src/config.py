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

# --- Dataset (Lending Club 2007-2018Q4) --------------------------------------
KAGGLE_DATASET = "wordsforthewise/lending-club"
RAW_FILENAME = "accepted_2007_to_2018Q4.csv.gz"

# --- Target ------------------------------------------------------------------
# Only resolved terminal loan statuses are retained to avoid right-censoring bias.
TARGET = "target"
POSITIVE_LABELS: list[str] = ["Charged Off", "Default"]
NEGATIVE_LABELS: list[str] = ["Fully Paid"]

# --- Cohort ------------------------------------------------------------------
# Restrict to 36-month individual loans with resolved terminal outcomes.
COHORT_FILTERS: dict[str, object] = {
    "term": " 36 months",
    "application_type": "Individual",
    "loan_status": POSITIVE_LABELS + NEGATIVE_LABELS,
}

# --- Temporal split (aligned with Module 2) ----------------------------------
TIME_COLUMN = "issue_d"
SPLIT_TRAIN_END = "2016-12-31"
SPLIT_VALID_END = "2017-12-31"

# --- Leakage blacklist -------------------------------------------------------
# Columns recorded AFTER origination/outcome is known (post-origination payment,
# recovery, hardship, settlement, and secondary-market/credit-pull updates).
LEAKY_COLUMNS: list[str] = [
    "recovery_amount",  # synthetic fixture & post-default recovery proxy
    "recoveries",
    "collection_recovery_fee",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "last_credit_pull_d",
    "last_fico_range_high",
    "last_fico_range_low",
    "out_prncp",
    "out_prncp_inv",
    "funded_amnt",
    "funded_amnt_inv",
    "debt_settlement_flag",
    "debt_settlement_flag_date",
    "settlement_status",
    "settlement_date",
    "settlement_amount",
    "settlement_percentage",
    "settlement_term",
    "hardship_flag",
    "hardship_type",
    "hardship_reason",
    "hardship_status",
    "deferral_term",
    "hardship_amount",
    "hardship_start_date",
    "hardship_end_date",
    "payment_plan_start_date",
    "hardship_length",
    "hardship_dpd",
    "hardship_loan_status",
    "orig_projected_additional_accrued_interest",
    "hardship_payoff_balance_amount",
    "hardship_last_payment_amount",
    "pymnt_plan",
]

# Columns used to construct the target, cohort filters, or temporal split, or pure IDs.
META_COLUMNS: list[str] = [
    "id",
    "member_id",
    "url",
    "loan_status",
    "issue_d",
    "period",
    "entity_id",
    "policy_code",
    "term",
    "application_type",
    TARGET,
]

# The official Lending Club field definitions explicitly place these fields at
# registration, in the loan request, or at origination. Unverified fields are
# held out until their timing can be established.
ORIGINATION_COLUMNS: list[str] = [
    "annual_inc",
    "home_ownership",
    "purpose",
    "fico_range_low",
    "fico_range_high",
]

# Underwriting/contract outputs that encode Lending Club's scorecard or loan
# terms. Keep out of the default set; verify timing before a sensitivity run.
GREY_ZONE_COLUMNS: list[str] = [
    "grade",
    "sub_grade",
    "int_rate",
    "installment",
]