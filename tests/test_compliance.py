"""Compliance with the brief — these run from day one, no src/ required.

They encode the mechanical requirements so a penalty cannot be lost by
oversight. The judgement-based ones (is the report in English? is the workload
balanced?) are checked by `scripts/check_compliance.py` and by you.
"""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_mandatory_archive_paths_exist():
    """Red-Flag Modifier 4 — non-compliant archive: −2 points."""
    required = [
        "requirements.txt",
        "notebooks",
        "report",
        "ai_governance/CONTRIBUTIONS.md",
        "ai_governance/PROMPT_LOG.md",
        "ai_governance/AI_AUDIT.md",
    ]
    missing = [r for r in required if not (ROOT / r).exists()]
    assert not missing, f"missing required paths: {missing}"


def test_requirements_are_pinned():
    """Criterion 3 requires pinned dependencies."""
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    loose = [
        line.strip()
        for line in req.splitlines()
        if line.strip() and not line.strip().startswith("#") and "==" not in line
    ]
    assert not loose, f"unpinned dependencies: {loose}"


def test_raw_data_is_not_committed():
    """Large data files in git break the clone and bloat the archive."""
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout (the submitted archive ships without .git)")
    tracked = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "--", "data"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    offenders = [
        Path(path)
        for path in tracked
        if Path(path).name != ".gitkeep"
    ]
    assert not offenders, (
        f"data/ contains tracked files other than .gitkeep: {offenders}. "
        "Remove them from Git tracking and keep them ignored locally."
    )


def test_every_guideline_document_exists():
    """One artefact per instruction in the guidelines."""
    expected = [
        "00_PROJECT_CHARTER.md",
        "01_DATA_DICTIONARY.md",
        "02_DATA_QUALITY_REPORT.md",
        "03_PREPROCESSING_RATIONALE.md",
        "04_LEARNING_TESTING_PLAN.md",
        "05_BASELINE_CARD.md",
        "06_SOTA_BENCHMARKS.md",
        "07_EVALUATION_PROTOCOL.md",
        "08_RISK_REGISTER.md",
        "09_BACKLOG.md",
        "10_LIMITATIONS_LOG.md",
        "11_ALGORITHM_CARD_DL.md",
        "MILESTONES.md",
    ]
    missing = [d for d in expected if not (ROOT / "docs" / d).exists()]
    assert not missing, f"missing guideline documents: {missing}"


def test_notebooks_cover_every_step():
    """Steps 1 to 4 of the guidelines each have at least one notebook."""
    for folder in [
        "step1_kickoff",
        "step2_standard_solutions",
        "step3_improved_automl",
        "step4_synthesis",
    ]:
        found = list((ROOT / "notebooks" / folder).glob("*.ipynb"))
        assert found, f"no notebook in notebooks/{folder}"


def test_automl_versions_are_present():
    """The guidelines version the pipeline 0.1 → 0.4 explicitly."""
    for v in ["v0_1", "v0_2", "v0_3", "v0_4"]:
        assert (ROOT / "src" / "automl" / f"{v}.py").exists(), f"missing src/automl/{v}.py"
