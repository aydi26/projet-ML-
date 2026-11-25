"""Build the Moodle archive with the exact hierarchy the brief requires.

    python scripts/make_submission.py --group 07

Produces:

    Group_07_DS_Project.zip
    |- requirements.txt
    |- notebooks/
    |- report/Report_Group_07.pdf
    |- ai_governance/CONTRIBUTIONS.md
    |- ai_governance/PROMPT_LOG.md
    |- ai_governance/AI_AUDIT.md
    |- src/ docs/ tests/ scripts/ experiments/configs/

A non-compliant archive costs 2 points, so this refuses to build when something
required is missing or still full of TODO placeholders. `--force` overrides —
use it only when you know exactly which check you are overriding.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = [
    "requirements.txt",
    "ai_governance/CONTRIBUTIONS.md",
    "ai_governance/PROMPT_LOG.md",
    "ai_governance/AI_AUDIT.md",
]

INCLUDE_DIRS = [
    "notebooks",
    "src",
    "docs",
    "tests",
    "scripts",
    # PROMPT_LOG.md links to prompts/P-*.md; shipping the log without the
    # transcripts loses the evidence for criterion 1 (4 points).
    "ai_governance",
    "experiments/configs",
    "report/figures",
    "report/latex",
]

EXCLUDE_PARTS = {".ipynb_checkpoints", "__pycache__", ".pytest_cache", ".git"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--group", required=True, help="group number, e.g. 07")
    ap.add_argument("--force", action="store_true", help="build despite failed checks")
    ap.add_argument("--skip-tests", action="store_true", help="do not run pytest first")
    args = ap.parse_args()

    gid = args.group.zfill(2)
    report_pdf = ROOT / "report" / f"Report_Group_{gid}.pdf"
    out = ROOT / f"Group_{gid}_DS_Project.zip"

    problems: list[str] = []

    for rel in REQUIRED_FILES:
        if not (ROOT / rel).exists():
            problems.append(f"missing required file: {rel}")

    if not report_pdf.exists():
        problems.append(
            f"missing {report_pdf.relative_to(ROOT)} — compile report/latex/main.tex "
            f"and name the output Report_Group_{gid}.pdf"
        )

    for rel in REQUIRED_FILES:
        p = ROOT / rel
        if p.exists():
            n = p.read_text(encoding="utf-8").count("TODO")
            if n:
                problems.append(f"{rel} still contains {n} TODO placeholder(s)")

    audit = ROOT / "ai_governance" / "AI_AUDIT.md"
    if audit.exists() and audit.read_text(encoding="utf-8").count("### A-") < 4:
        problems.append("AI_AUDIT.md has fewer than 4 entries (rubric requires >= 4)")

    plog = ROOT / "ai_governance" / "PROMPT_LOG.md"
    if plog.exists():
        n = plog.read_text(encoding="utf-8").count("### P-")
        if not 4 <= n <= 6:
            problems.append(f"PROMPT_LOG.md has {n} entries (rubric requires 4-6)")

    data_files = [p for p in (ROOT / "data").rglob("*") if p.is_file() and p.name != ".gitkeep"]
    if data_files:
        problems.append(f"{len(data_files)} raw data file(s) in data/ — they must not be shipped")

    if not args.skip_tests:
        print("Running the test suite...")
        rc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True
        )
        if rc.returncode != 0:
            problems.append("pytest failed — fix before submitting")
            print(rc.stdout[-2000:])

    if problems:
        print("\nSubmission is NOT compliant:\n")
        for p in problems:
            print(f"  - {p}")
        if not args.force:
            print("\nFix these, or re-run with --force if you understand the consequence.")
            return 1
        print("\n--force given: building anyway.\n")

    files: list[tuple[Path, str]] = [(ROOT / r, r) for r in REQUIRED_FILES]
    if report_pdf.exists():
        files.append((report_pdf, f"report/Report_Group_{gid}.pdf"))

    for d in INCLUDE_DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if p.is_file() and not EXCLUDE_PARTS & set(p.parts) and p.name != ".gitkeep":
                files.append((p, str(p.relative_to(ROOT)).replace("\\", "/")))

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for src, arc in files:
            zf.write(src, f"Group_{gid}_DS_Project/{arc}")

    print(f"\nBuilt {out.name} — {len(files)} files, {out.stat().st_size / 1e6:.1f} MB")
    print("\nTop of the archive:")
    with zipfile.ZipFile(out) as zf:
        for name in sorted(zf.namelist())[:20]:
            print(f"  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
