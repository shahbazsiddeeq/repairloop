"""EvalPlus adapter (HumanEval+ and MBPP+).

The split here is not arbitrary -- it is the one the data already encodes, and it
happens to reproduce the exact situation the study is about.

EvalPlus keeps the ORIGINAL benchmark inputs (`base_input`) separate from the
inputs it generated to expose plausible-but-wrong programs (`plus_input`). The
original inputs are the weak suite that EvalPlus showed lets incorrect solutions
pass; the generated ones are the strengthened ground truth. Using the originals
as the visible set and the strengthened ones as the hidden set therefore models
a developer iterating against the thin suite they happen to have while
correctness is judged against something stricter -- which is precisely the
overfitting scenario under measurement.

It also means we author no tests at all: the partition is upstream's own.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Iterator

from .base import Substrate, Task, TestUnit

UPSTREAM_VERSIONS = {
    "humanevalplus": "v0.1.10",
    "mbppplus": "v0.2.0",
}

#: Same problem shipped twice upstream, found by the overlap audit
#: (data/audit/overlap_report.json). Keeping both would give one problem two
#: votes in every statistic. Convention: the lower task id stays.
DUPLICATE_EXCLUSIONS = {
    "mbppplus": {
        "Mbpp/608": "duplicate of Mbpp/67 (Bell numbers; solutions identical "
        "except entry-point capitalisation bell_number/bell_Number)",
    },
    "humanevalplus": {},
}


class EvalPlusSubstrate(Substrate):
    """Shared implementation; `HumanEvalPlus` and `MbppPlus` differ only in data."""

    license_id = "Apache-2.0"
    #: The rule is positional -- every base_input is visible, every plus_input
    #: is hidden -- so the counts determine the assignment exactly.
    enumerate_uids = False

    def __init__(self, jsonl_gz_path: str | Path) -> None:
        self.path = Path(jsonl_gz_path)
        self.exclusions: list[dict] = []

    def split_rule(self) -> str:
        return (
            "Upstream distributes each task's inputs in two fields: 'base_input', "
            "the original benchmark test inputs, and 'plus_input', the inputs "
            "EvalPlus generated to expose plausible-but-wrong solutions. We use "
            "the original inputs as the visible set and the generated inputs as "
            "the hidden set. No test is written, moved, or modified by us; the "
            "partition is upstream's own distinction between the original suite "
            "and its strengthened extension. Each input case is one test unit, "
            "identified by its index within its field. Tasks with an empty side "
            "are excluded."
        )

    @staticmethod
    def _open(path: Path):
        if path.suffix == ".gz":
            return gzip.open(path, "rt", encoding="utf-8")
        return open(path, "r", encoding="utf-8")

    def load(self) -> Iterator[Task]:
        with self._open(self.path) as fh:
            rows = [json.loads(line) for line in fh if line.strip()]

        self.exclusions = []
        dupes = DUPLICATE_EXCLUSIONS.get(self.name, {})
        for row in rows:
            task_id = str(row["task_id"])
            if task_id in dupes:
                self.exclusions.append(
                    {"task_id": task_id, "reason": "duplicate_task", "detail": dupes[task_id]}
                )
                continue
            base = row.get("base_input") or []
            plus = row.get("plus_input") or []
            if not base or not plus:
                # Both sides must exist; a task without generated inputs has no
                # strengthened ground truth to grade against.
                self.exclusions.append(
                    {
                        "task_id": task_id,
                        "reason": "empty_side",
                        "detail": f"base_input={len(base)}, plus_input={len(plus)}",
                    }
                )
                continue

            # One unit per input case. The serialised input IS the test's
            # content, so the fingerprint changes if upstream ever revises a case.
            visible = tuple(
                TestUnit(uid=f"base[{i}]", source=json.dumps(inp, sort_keys=True, default=str))
                for i, inp in enumerate(base)
            )
            hidden = tuple(
                TestUnit(uid=f"plus[{i}]", source=json.dumps(inp, sort_keys=True, default=str))
                for i, inp in enumerate(plus)
            )

            yield Task(
                task_id=task_id,
                substrate=self.name,
                prompt=str(row["prompt"]),
                entry_point=str(row["entry_point"]),
                visible_tests=visible,
                hidden_tests=hidden,
                preamble="",
                reference_solution=str(row.get("canonical_solution", "")),
                metadata={
                    "upstream_version": UPSTREAM_VERSIONS.get(self.name, "unknown"),
                    "atol": row.get("atol", 0),
                    "contract": row.get("contract", ""),
                    "n_visible": len(visible),
                    "n_hidden": len(hidden),
                },
            )


class HumanEvalPlus(EvalPlusSubstrate):
    name = "humanevalplus"
    upstream_url = "https://github.com/evalplus/humanevalplus_release"


class MbppPlus(EvalPlusSubstrate):
    name = "mbppplus"
    upstream_url = "https://github.com/evalplus/mbppplus_release"
