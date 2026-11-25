from __future__ import annotations

import pandas as pd


def test_build_cohort_caches_mixed_id_chunks_as_strings(tmp_path, monkeypatch):
    from src.data import cohort

    raw_path = tmp_path / "raw.csv"
    ids = list(range(200_000)) + ["39310118"]
    pd.DataFrame(
        {
            "id": ids,
            "term": [" 36 months"] * len(ids),
            "application_type": ["Individual"] * len(ids),
            "loan_status": ["Fully Paid"] * len(ids),
            "issue_d": ["Oct-2014"] * len(ids),
        }
    ).to_csv(raw_path, index=False)

    monkeypatch.setattr(cohort, "_raw_path", lambda: raw_path)
    monkeypatch.setattr(
        cohort,
        "raw_columns",
        lambda: ["id", "term", "application_type", "loan_status", "issue_d"],
    )
    monkeypatch.setattr(cohort, "DATA_INTERIM", tmp_path)
    monkeypatch.setattr(cohort, "COHORT_CACHE", tmp_path / "cohort.parquet")
    monkeypatch.setattr(cohort, "AUDIT_CACHE", tmp_path / "filter_audit.parquet")

    df = cohort.build_cohort(force=True)

    assert str(df["id"].dtype) == "string"
    assert df["id"].iloc[-1] == "39310118"
    assert pd.read_parquet(cohort.COHORT_CACHE)["id"].iloc[-1] == "39310118"
