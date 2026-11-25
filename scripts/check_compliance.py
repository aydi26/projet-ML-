"""Check the repository against every requirement in the brief.

    python scripts/check_compliance.py
    python scripts/check_compliance.py --strict   # TODO placeholders become errors

Run this before each milestone and before building the submission. It encodes
the mechanical requirements so a penalty cannot be lost by oversight.

What it CANNOT check, and you must:
  - whether the report is actually in English (grade ÷ 2 otherwise)
  - whether governance entries are substantive rather than filler
  - whether the workload really is balanced
  - whether every citation has been verified against its source
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OK, WARN, FAIL = "  [ok]  ", "  [warn]", "  [FAIL]"


class Report:
    def __init__(self, strict: bool) -> None:
        self.strict = strict
        self.failures: list[str] = []
        self.warnings: list[str] = []

    def check(self, label: str, passed: bool, detail: str = "") -> None:
        print(f"{OK if passed else FAIL} {label}{(' — ' + detail) if detail and not passed else ''}")
        if not passed:
            self.failures.append(label)

    def warn(self, label: str, clean: bool, detail: str = "") -> None:
        if clean:
            print(f"{OK} {label}")
            return
        print(f"{WARN} {label}{(' — ' + detail) if detail else ''}")
        (self.failures if self.strict else self.warnings).append(label)


def section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def count(path: Path, pattern: str) -> int:
    if not path.exists():
        return 0
    return len(re.findall(pattern, path.read_text(encoding="utf-8"), re.MULTILINE))


def git_tracked_data() -> list[str] | None:
    """Files tracked under data/, or None when this is not a git checkout."""
    if not (ROOT / ".git").exists():
        return None
    try:
        out = subprocess.run(
            ["git", "-C", str(ROOT), "ls-files", "--", "data"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return [line for line in out.splitlines() if Path(line).name != ".gitkeep"]


def substantive_entries(path: Path, pattern: str) -> int:
    """Count governance entries that are actually written, not TODO stubs.

    Counting headings alone reported "5 entries" for a file holding two real
    ones and three `*TODO(C)*` placeholders, so the check passed while the
    criterion was failing.
    """
    if not path.exists():
        return 0
    text = path.read_text(encoding="utf-8")
    blocks = re.split(pattern, text, flags=re.MULTILINE)[1:]
    return sum(
        1
        for block in blocks
        if "TODO" not in block.split("\n### ")[0] and "**Author:**" in block
    )


def todos(path: Path) -> int:
    """Count unresolved placeholders.

    Markdown files use the literal `TODO`; the LaTeX report uses the `\\todo{}`
    macro. Counting only the former would report a report full of placeholders
    as finished.
    """
    if not path.exists():
        return 0
    text = path.read_text(encoding="utf-8")
    return text.count("TODO") + text.count("\\todo{")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strict", action="store_true", help="treat TODO placeholders as errors")
    args = ap.parse_args()
    r = Report(args.strict)

    print("Compliance check — ML-2026 project brief")

    # -- Mandatory archive structure (Red-Flag Modifier 4: -2 pts) -----------
    section("Mandatory archive structure")
    for rel in [
        "requirements.txt",
        "notebooks",
        "report",
        "ai_governance/CONTRIBUTIONS.md",
        "ai_governance/PROMPT_LOG.md",
        "ai_governance/AI_AUDIT.md",
    ]:
        r.check(rel, (ROOT / rel).exists())

    # -- Reproducibility (criterion 3: 3 pts) --------------------------------
    section("Reproducibility — criterion 3 (3 pts)")
    req = ROOT / "requirements.txt"
    if req.exists():
        loose = [
            ln.strip()
            for ln in req.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#") and "==" not in ln
        ]
        r.check("dependencies pinned", not loose, f"unpinned: {loose}")
    # "Committed" means tracked by git, not present on disk: every teammate is
    # told to download the 1.6 GB CSV into data/raw/, so scanning the working
    # tree failed the check precisely for people who followed the README.
    # tests/test_compliance.py asserts the same property the same way.
    tracked_data = git_tracked_data()
    if tracked_data is None:
        r.warn("no raw data committed", True)
        print("          (not a git checkout — skipped)")
    else:
        r.check(
            "no raw data committed",
            not tracked_data,
            f"{len(tracked_data)} tracked file(s) under data/",
        )
    r.check("test suite present", any((ROOT / "tests").glob("test_*.py")))

    # -- Governance (criteria 1 & 2: 9 pts) ----------------------------------
    section("AI governance — criteria 1 & 2 (9 pts)")
    plog = ROOT / "ai_governance" / "PROMPT_LOG.md"
    audit = ROOT / "ai_governance" / "AI_AUDIT.md"

    n_prompts = substantive_entries(plog, r"^### P-\d")
    n_audits = substantive_entries(audit, r"^### A-\d")
    r.check(f"PROMPT_LOG: 4–6 written entries (found {n_prompts})", 4 <= n_prompts <= 6)
    r.check(f"AI_AUDIT: >= 4 written entries (found {n_audits})", n_audits >= 4)

    for f in (plog, audit, ROOT / "ai_governance" / "CONTRIBUTIONS.md"):
        r.warn(f"{f.name} has no TODO placeholders", todos(f) == 0, f"{todos(f)} left")

    # -- Guideline documents -------------------------------------------------
    section("Guideline coverage — one artefact per instruction")
    for doc, step in [
        ("00_PROJECT_CHARTER.md", "Step 1 — business objectives & scope"),
        ("01_DATA_DICTIONARY.md", "Step 2.1 — define variables"),
        ("02_DATA_QUALITY_REPORT.md", "Step 2.1 — quality, imbalance, correlation"),
        ("03_PREPROCESSING_RATIONALE.md", "Step 2.1 — preprocessing with justifications"),
        ("04_LEARNING_TESTING_PLAN.md", "Step 2.2 — learning & testing plan"),
        ("05_BASELINE_CARD.md", "Step 2.3 — baseline & calibration"),
        ("06_SOTA_BENCHMARKS.md", "Step 2.4 — state-of-the-art benchmarks"),
        ("07_EVALUATION_PROTOCOL.md", "Step 2.5 — evaluation protocol"),
        ("08_RISK_REGISTER.md", "Step 2.5 — risks & failure modes"),
        ("09_BACKLOG.md", "Step 2.5 — prioritised plan"),
        ("10_LIMITATIONS_LOG.md", "Step 3.1 — limitations per version"),
        ("11_ALGORITHM_CARD_DL.md", "Step 3.6-3.7 — out-of-course algorithm"),
    ]:
        r.check(f"{doc:<32} {step}", (ROOT / "docs" / doc).exists())

    # -- AutoML versions -----------------------------------------------------
    section("AutoML versions — Step 3")
    for v, label in [
        ("v0_1", "standard"),
        ("v0_2", "advanced algorithms"),
        ("v0_3", "ensemble (Step 3.5)"),
        ("v0_4", "out-of-course algorithm (Step 3.6)"),
    ]:
        r.check(f"src/automl/{v}.py — {label}", (ROOT / "src" / "automl" / f"{v}.py").exists())

    # -- Report --------------------------------------------------------------
    section("Report")
    tex = ROOT / "report" / "latex" / "main.tex"
    r.check("LaTeX source present (bonus +1/+2)", tex.exists())
    pdfs = list((ROOT / "report").glob("Report_Group_*.pdf"))
    r.warn("compiled Report_Group_XX.pdf present", bool(pdfs), "not compiled yet")
    if tex.exists():
        r.warn("report has no TODO placeholders", todos(tex) == 0, f"{todos(tex)} left")

    # -- Manual checks -------------------------------------------------------
    section("Manual checks — not automatable")
    for item in [
        "Report written in ENGLISH (otherwise the grade is DIVIDED BY 2)",
        "Each of the 4 students authored >= 1 PROMPT_LOG and >= 1 AI_AUDIT entry (-2 each)",
        "Every citation verified against its source (fabricated refs = major failure)",
        "No uncaught data leakage (technical grade capped at 10/20)",
        "Substantial AI-generated content disclosed in PROMPT_LOG (-4 otherwise)",
        "Each owner can explain every line of their own module (criterion 5)",
    ]:
        print(f"  [ ? ]  {item}")

    # -- Verdict -------------------------------------------------------------
    section("Verdict")
    if r.failures:
        print(f"{len(r.failures)} blocking issue(s):")
        for f in r.failures:
            print(f"  - {f}")
    if r.warnings:
        print(f"{len(r.warnings)} warning(s) (not blocking, use --strict to enforce):")
        for w in r.warnings:
            print(f"  - {w}")
    if not r.failures and not r.warnings:
        print("All automated checks passed. The manual list above is still on you.")
    return 1 if r.failures else 0


if __name__ == "__main__":
    sys.exit(main())
