"""Run artefacts: configs in, metrics out. Owner: Module 3.

Implements the experiment-tracking contract of
docs/07_EVALUATION_PROTOCOL.md section 3: every reported number must be
traceable to a config, a seed and a git commit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def run_id(version: str, model: str, seed: int, date: str) -> str:
    """Build the canonical run identifier.

    Convention is fixed in docs/07_EVALUATION_PROTOCOL.md section 3.
    """
    raise NotImplementedError("TODO(M3)")


def save_config(config: dict[str, Any], rid: str) -> Path:
    """Write experiments/configs/<rid>.yaml. Committed to git.

    Must record the git commit hash so a result can be tied to the exact code
    that produced it.
    """
    raise NotImplementedError("TODO(M3)")


def save_results(metrics: dict[str, Any], rid: str) -> Path:
    """Write experiments/results/<rid>.json. Gitignored (regenerable)."""
    raise NotImplementedError("TODO(M3)")


def load_results(rid: str) -> dict[str, Any]:
    """Read back a stored result."""
    raise NotImplementedError("TODO(M3)")
