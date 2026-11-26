"""Run artefacts: configs in, metrics out. Owner: Module 3.

Implements the experiment-tracking contract of
docs/07_EVALUATION_PROTOCOL.md section 3: every reported number must be
traceable to a config, a seed and a git commit.

    rid = run_id("v0_1", "logreg", 42, "20261126")
    save_config({...}, rid)    # experiments/configs/<rid>.yaml   committed
    save_results({...}, rid)   # experiments/results/<rid>.json   gitignored
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .. import config

# One field of a run id: letters, digits, dot, dash, single underscores.
# "__" is reserved as the field separator, so a field may not contain it.
_FIELD = re.compile(r"^(?!.*__)[A-Za-z0-9][A-Za-z0-9._-]*$")


def run_id(version: str, model: str, seed: int, date: str) -> str:
    """Build the canonical run identifier, e.g. ``v0_1__logreg__seed42__20261126``.

    Four fields joined by ``__`` so the id can be split back unambiguously.
    `date` is passed in, not read from the clock, so that re-running a script
    reproduces the same id instead of silently creating a new one.
    """
    for name, value in (("version", version), ("model", model)):
        if not isinstance(value, str) or not _FIELD.match(value):
            raise ValueError(f"{name}={value!r}: use letters, digits, '.', '-' or single '_'.")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if not (isinstance(date, str) and re.fullmatch(r"\d{8}", date)):
        raise ValueError(f"date={date!r}: expected YYYYMMDD.")
    return f"{version}__{model}__seed{seed}__{date}"


def _git_state() -> dict[str, Any]:
    """Commit hash and whether the working tree had uncommitted changes.

    A result produced from uncommitted code cannot be tied to a commit, so the
    `dirty` flag is recorded rather than hidden. Untracked files are ignored:
    here they are run artefacts, and counting them flagged every v0.1 config
    after the first as dirty, because the earlier configs were still untracked.
    The cost: a new source file that is not yet committed goes unnoticed, so
    commit the code before a run.
    """
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=config.ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _to_builtin(obj: Any) -> Any:
    """Convert numpy scalars/arrays and paths so YAML and JSON can write them."""
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_builtin(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def save_config(config_dict: dict[str, Any], rid: str, *, overwrite: bool = False) -> Path:
    """Write experiments/configs/<rid>.yaml. Committed to git.

    Adds the run id and the git state. Refuses to overwrite an existing config
    unless asked: a committed config is the record of what produced a reported
    number, and replacing it silently would break that link.
    """
    path = config.CONFIGS / f"{rid}.yaml"
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path.name} already exists; pass overwrite=True to replace it.")
    record = {"run_id": rid, "git": _git_state(), **_to_builtin(config_dict)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(record, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def save_results(metrics: dict[str, Any], rid: str) -> Path:
    """Write experiments/results/<rid>.json. Gitignored (regenerable)."""
    path = config.RESULTS / f"{rid}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"run_id": rid, **_to_builtin(metrics)}
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return path


def save_predictions(p: np.ndarray, rid: str) -> Path:
    """Write experiments/results/<rid>.npy: validation probabilities, row order kept.

    Later versions (and module 4) compare against a model with a PAIRED
    bootstrap, which needs the raw probabilities on the same rows, not the
    aggregated score. Gitignored with the other results.
    """
    p = np.asarray(p, dtype=float).ravel()
    path = config.RESULTS / f"{rid}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, p)
    return path


def load_predictions(rid: str) -> np.ndarray:
    path = config.RESULTS / f"{rid}.npy"
    if not path.exists():
        raise FileNotFoundError(f"No predictions for {rid!r}; re-run the experiment.")
    return np.load(path)


def load_results(rid: str) -> dict[str, Any]:
    """Read back a stored result."""
    path = config.RESULTS / f"{rid}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No result for {rid!r} in {config.RESULTS}. Results are gitignored: "
            "re-run the experiment that produced it."
        )
    return json.loads(path.read_text(encoding="utf-8"))
