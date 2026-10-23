"""Environment capture for the run manifest.

A trajectory is only interpretable against the environment that produced it.
Three things here change results silently if they drift:

  THE STATIC ANALYSERS decide what the ALL-* arms are told. Flake8's findings
  come from pycodestyle/pyflakes/mccabe, not from flake8 itself, so pinning
  `flake8` alone pins nothing that matters; each plugin is captured separately.
  Bandit's rule set changes between minor releases, moving security counts.

  THE GRADING INTERPRETER decides pass/fail. It is a different interpreter from
  the one running this code -- a pinned 3.12 venv holding 2024-era library
  versions, because the references were written against those and a current
  pandas/numpy fails them for reasons that have nothing to do with the model.

  THE CODE ITSELF. The commit SHA, plus whether the tree was dirty when the run
  started. A run from an uncommitted working tree is not reproducible and the
  manifest should say so rather than imply a clean provenance.

requirements.txt previously claimed versions were "recorded in each run
manifest"; they were not. This module makes the claim true.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]

#: Analysers whose output reaches a prompt or a recorded metric. Each is
#: imported rather than shelled out to, so the version reported is the one this
#: process actually uses -- a PATH-resolved binary may be a different install.
_ANALYSER_MODULES = ("flake8", "pycodestyle", "pyflakes", "mccabe", "radon", "bandit")


def _module_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception as exc:  # pragma: no cover -- absence is itself the record
        return f"unavailable ({type(exc).__name__})"


def _git(*args: str) -> str:
    try:
        out = subprocess.run(("git", *args), cwd=_ROOT, capture_output=True,
                             text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else "unavailable"
    except Exception:
        return "unavailable"


def _grading_env(grading_python: Path | str | None) -> dict:
    """Versions inside the pinned grading interpreter, not this one."""
    if not grading_python or not Path(grading_python).exists():
        return {"python": "unavailable"}
    # EVERY installed distribution, not a hand-picked list. The earlier version
    # named eight packages -- which were precisely the eight already pinned
    # exactly, so the record covered only what could not drift and omitted
    # chardet, nltk, faker, lxml, sympy and the rest, whose versions two
    # reference exclusions already name as their cause.
    probe = (
        "import json,sys,platform\n"
        "from importlib.metadata import distributions\n"
        "pk={}\n"
        "for d in distributions():\n"
        "    try: pk[d.metadata['Name']]=d.version\n"
        "    except Exception: pass\n"
        "print(json.dumps({'python':sys.version.split()[0],"
        "'machine':platform.machine(),'n_packages':len(pk),"
        "'packages':dict(sorted(pk.items()))}))"
    )
    try:
        out = subprocess.run([str(grading_python), "-c", probe],
                             capture_output=True, text=True, timeout=60)
        return json.loads(out.stdout) if out.returncode == 0 else {"python": "probe failed"}
    except Exception as exc:
        return {"python": f"probe failed ({type(exc).__name__})"}


def capture(*, grading_python: Path | str | None = None,
            split_manifests: dict[str, str] | None = None) -> dict:
    """Everything needed to say which environment produced a run.

    `split_manifests` maps substrate -> the frozen split file's SHA-256, so a
    run cannot later be misattributed to a different split revision.
    """
    # Cleanliness is judged over the paths that DETERMINE BEHAVIOUR. A run
    # writes into data/quality-cache and data/audit as it goes, so a whole-tree
    # check reports "dirty" on every run and the flag stops carrying
    # information. Uncommitted code is the thing that makes a run
    # irreproducible; generated data churn is expected.
    _CODE_PREFIXES = ("src/", "scripts/", "tests/", "configs/",
                      "pyproject.toml", "requirements", "constraints")
    # Strip the two status columns, then whitespace -- slicing a fixed offset
    # mis-parses staged entries, whose columns are filled differently.
    changed = [ln[2:].strip() for ln in _git("status", "--porcelain").splitlines()]
    code_changed = [p for p in changed if p.startswith(_CODE_PREFIXES)]
    return {
        "code": {
            "commit": _git("rev-parse", "HEAD"),
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            # Recorded honestly: uncommitted code means the commit above does
            # not describe what actually ran.
            "code_tree_clean": not code_changed,
            "uncommitted_code": code_changed[:20],
            "n_generated_files_changed": len(changed) - len(code_changed),
        },
        "driver_env": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "analysers": {m: _module_version(m) for m in _ANALYSER_MODULES},
        },
        "grading_env": _grading_env(grading_python),
        "splits": split_manifests or {},
    }
