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
# docs/04 section 6 requires a model comparison to hold across three seeds.
SEEDS: tuple[int, ...] = (42, 43, 44)

# --- Dataset (Lending Club 2007-2018Q4) --------------------------------------
KAGGLE_DATASET = "wordsforthewise/lending-club"

# Kaggle ships the gzipped file; the Hugging Face mirror
# (`codesignal/lending-club-loan-accepted`) ships it uncompressed. Both decode
# to the same 2,260,701-line, 151-column CSV, so `loading._raw_path()` accepts
# either suffix instead of forcing every teammate onto one download route.
RAW_FILENAME = "accepted_2007_to_2018Q4.csv"
RAW_FILENAME_VARIANTS: tuple[str, ...] = (
    "accepted_2007_to_2018Q4.csv",
    "accepted_2007_to_2018Q4.csv.gz",
)

# SHA-256 of the *uncompressed* CSV, measured 2026-11-25. The gzipped Kaggle
# artefact necessarily hashes differently, so this is checked only when the
# resolved file is the plain .csv (see `loading.verify_raw_checksum`).
RAW_SHA256_CSV = "3eae03c28fd9d2e8a076ebeb73507e8d4d0f44d90500decdb0936e0933d1f36a"
RAW_N_LINES = 2_260_701  # data lines in the file
RAW_N_LOANS = 2_260_668  # after dropping the 33 non-loan aggregate rows
RAW_N_COLUMNS = 151

# --- Target ------------------------------------------------------------------
# Only resolved terminal loan statuses are retained to avoid right-censoring bias.
TARGET = "target"
POSITIVE_LABELS: list[str] = ["Charged Off", "Default"]
NEGATIVE_LABELS: list[str] = ["Fully Paid"]

# --- Cohort ------------------------------------------------------------------
# Restrict to 36-month individual loans with resolved terminal outcomes that
# have had the full 36 months to produce one.
COHORT_FILTERS: dict[str, object] = {
    "term": " 36 months",
    "application_type": "Individual",
    "loan_status": POSITIVE_LABELS + NEGATIVE_LABELS,
}

# Maturity window. The snapshot stops in 2018-12, so a 36-month loan issued
# after 2015-12 cannot have reached its term. Keeping only *resolved* loans
# outside this window silently turns "not yet defaulted" into "repaid":
# measured, the resolved-status filter keeps 100% of 2012-2015 issuance but
# only 71.9% of 2016, 40.6% of 2017 and 12.1% of 2018. Without the window the
# label means "defaulted within 36 months" early on and "terminated within
# <= 12 months" at the end of the file. See docs/04 section 2.1.
COHORT_VINTAGE_START = "2012-01"  # platform regime before this is small and different
COHORT_VINTAGE_END = "2015-12"    # last vintage fully matured before the snapshot

# --- Temporal split (aligned with Module 2) ----------------------------------
# Out-of-time, inside the maturity window, measured on 589,249 loans:
#   train 2012-01..2014-12  306,462 rows  13.25% default
#   valid 2015-01..2015-06  120,790 rows  15.12% default
#   test  2015-07..2015-12  161,997 rows  14.70% default
TIME_COLUMN = "issue_d"
SPLIT_TRAIN_END = "2014-12-31"
SPLIT_VALID_END = "2015-06-30"

# --- Leakage blacklist -------------------------------------------------------
# Columns recorded AFTER origination/outcome is known (post-origination payment,
# recovery, hardship, settlement, and secondary-market/credit-pull updates).
LEAKY_COLUMNS: list[str] = [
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

# Test-fixture-only names. `tests/conftest.py` invents `recovery_amount` to give
# the leakage guard something to catch; it does not exist in the raw schema, so
# it is kept out of LEAKY_COLUMNS (which is checked against the real header by
# `tests/test_leakage.py::test_blacklist_names_exist_in_the_raw_schema`).
FIXTURE_LEAKY_COLUMNS: list[str] = ["recovery_amount"]

# NOT leakage: `funded_amnt` / `funded_amnt_inv` are committed at listing time,
# i.e. before `issue_d`, and measured equal to `loan_amnt` on 100% of sampled
# rows. They are dropped as redundant with `loan_amnt`, not as post-outcome
# information. Keeping them in LEAKY_COLUMNS mislabelled the reason and would
# be indefensible at the oral.
REDUNDANT_COLUMNS: list[str] = ["funded_amnt", "funded_amnt_inv"]

# Columns used to construct the target, cohort filters, or temporal split, or pure IDs.
META_COLUMNS: list[str] = [
    "id",
    "member_id",
    "url",
    "loan_status",
    "issue_d",
    # The split label travels with the frame once add_split_column has run. It
    # is inert under a strict out-of-time fit, but under any cross-validation
    # on the tagged frame it is direct leakage, so it is excluded by name.
    "split",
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