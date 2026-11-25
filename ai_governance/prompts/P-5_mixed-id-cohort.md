# P-5 transcript excerpt: mixed identifier dtype in cohort caching

**Status:** error excerpt only. The full earlier assistant/user exchange was not
retained in this repository. O should append the complete transcript if it is
available before final submission.

## User command

```powershell
python -c "from src.data.cohort import build_cohort, filter_audit, cohort_summary; df = build_cohort(); print('Shape:', df.shape); print(filter_audit()); print(cohort_summary(df))"
```

## Reported error

```text
pyarrow.lib.ArrowInvalid: ("Could not convert '39310118' with type str:
tried to convert to int64", 'Conversion failed for column id with type object')
```

The fix sets `dtype={"id": "string"}` in the chunked read and tests that the
late string ID remains unchanged after Parquet caching and reload.
