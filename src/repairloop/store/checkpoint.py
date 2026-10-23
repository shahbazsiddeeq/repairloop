"""Append-only, resumable run store.

Design constraint driving this module: a run spans days and thousands of paid
API calls. A crash, a rate-limit, a laptop sleeping, or a killed process must
never cost more than the single in-flight call. Therefore:

  * every completed unit of work is appended to a JSONL log immediately;
  * the log is append-only -- nothing is ever rewritten, so a torn write can
    corrupt at most the final line, which is detected and dropped on load;
  * resume is by *content key*, not by position, so re-running the same command
    skips finished work regardless of ordering or concurrency.

The store is deliberately plain text: it can be inspected with `tail`, recovered
by hand, and diffed. Losing the ability to debug a 4,000-trajectory run at 2am
is a bigger risk than the disk space.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator


class CorruptRecord(Exception):
    pass


def _atomic_write(path: Path, text: str) -> None:
    """Write via temp file + rename so readers never observe a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@dataclass
class RunStore:
    """One experiment run's durable state.

    Args:
        root: directory holding this run's files.
        run_id: stable identifier; the same run_id resumes the same work.
    """

    root: Path
    run_id: str

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def log_path(self) -> Path:
        return self.root / f"{self.run_id}.jsonl"

    @property
    def manifest_path(self) -> Path:
        return self.root / f"{self.run_id}.manifest.json"

    # ---- writing -------------------------------------------------------

    def append(self, record: dict[str, Any]) -> None:
        """Append one completed unit of work and fsync it.

        fsync on every record is deliberate: the cost is microseconds against
        API calls measured in seconds, and it is what makes "we never lose more
        than the in-flight call" true rather than aspirational.
        """
        if "key" not in record:
            raise ValueError("record must carry a 'key' for resume matching")
        line = json.dumps(record, ensure_ascii=False, sort_keys=True)
        if "\n" in line:
            raise ValueError("record serialised to a multi-line string")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def write_manifest(self, manifest: dict[str, Any]) -> None:
        """Record the run's identity: config, substrate fingerprints, versions.

        Written atomically and never appended to, so it always describes the run
        as a whole and can be compared across resumes to catch a config drift.
        """
        _atomic_write(self.manifest_path, json.dumps(manifest, indent=2, sort_keys=True))

    # ---- reading -------------------------------------------------------

    def read(self, *, strict: bool = False) -> Iterator[dict[str, Any]]:
        """Yield records, tolerating a torn final line from a crash.

        A truncated last line is expected after a hard kill and is dropped with
        a warning. A corrupt line anywhere else means real damage: it raises
        under strict=True so a wrong analysis is never run on a damaged log.
        """
        if not self.log_path.exists():
            return
        with open(self.log_path, "r", encoding="utf-8") as fh:
            lines = fh.readlines()
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                is_last = i == len(lines) - 1
                if is_last and not strict:
                    # Torn write during a crash: the only recoverable case.
                    continue
                raise CorruptRecord(
                    f"{self.log_path}:{i + 1} is not valid JSON ({exc}); "
                    "the log is damaged -- restore from the milestone backup"
                ) from exc

    def completed_keys(self) -> set[str]:
        """Keys already finished, used to skip work on resume."""
        return {r["key"] for r in self.read() if "key" in r}

    def is_done(self, key: str) -> bool:
        return key in self.completed_keys()

    # ---- integrity -----------------------------------------------------

    def verify(self) -> list[str]:
        """Check the log for damage and duplicate work. Empty list == healthy."""
        problems: list[str] = []
        seen: set[str] = set()
        try:
            for rec in self.read(strict=True):
                key = rec.get("key")
                if key is None:
                    problems.append("record without 'key'")
                elif key in seen:
                    problems.append(f"duplicate key (work done twice): {key}")
                else:
                    seen.add(key)
        except CorruptRecord as exc:
            problems.append(str(exc))
        return problems
