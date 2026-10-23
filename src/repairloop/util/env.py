"""Loading API keys from a local .env file.

Keys are read from the environment at call time and never stored in a record,
a manifest, or the repository. `.env` is gitignored; `.env.example` is the
committed template. This loader exists so a run picks the keys up without the
operator having to export them in every shell.

No third-party dependency: the format we need is KEY=VALUE lines, and adding a
package for that would be one more thing to pin in the artifact.
"""

from __future__ import annotations

import os
from pathlib import Path

#: Repository root (…/Code), where .env lives.
_ROOT = Path(__file__).resolve().parents[3]


def load_dotenv(path: str | Path | None = None, *, override: bool = False) -> list[str]:
    """Load KEY=VALUE pairs into os.environ. Returns the names that were set.

    Existing environment variables win unless `override` is set: a key exported
    in the shell is usually the deliberate one, and silently replacing it would
    make a run use a different account than the operator expected.

    Returns names only -- never values -- so a caller can log what was loaded
    without leaking a secret into a terminal or a log file.
    """
    env_path = Path(path) if path else _ROOT / ".env"
    if not env_path.exists():
        return []

    loaded: list[str] = []
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key or not value:
            continue
        if key in os.environ and not override:
            continue
        os.environ[key] = value
        loaded.append(key)
    return loaded


def require(*names: str) -> None:
    """Fail fast with an actionable message if a key is missing.

    Better here than deep inside a retry loop after a run has already started
    spending on the models whose keys ARE present.
    """
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise RuntimeError(
            f"missing API key(s): {', '.join(missing)}. "
            f"Copy .env.example to .env and fill them in, or export them."
        )


def redact(value: str | None) -> str:
    """Render a key for display without disclosing it."""
    if not value:
        return "(unset)"
    return f"{value[:6]}…{value[-4:]}" if len(value) > 14 else "(set)"
