"""Substrate adapter interface.

A *substrate* is a benchmark supplying tasks whose tests can be partitioned into a
disjoint VISIBLE set (shown to the model as repair feedback) and HIDDEN set (used
only for grading). Every substrate is reached through this interface, so the
experiment driver never contains benchmark-specific logic.

The split contract is the load-bearing invariant of the whole study:

    visible ∩ hidden = ∅        and        visible ∪ hidden = all tests

If that fails for a task, the task is excluded rather than silently repaired --
a leaked hidden test would inflate measured correctness and destroy the
overfitting measurement that the paper rests on.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator, Sequence


@dataclass(frozen=True)
class TestUnit:
    """One independently runnable test.

    `uid` must be stable across runs and machines: it is what the split is
    computed from, so an unstable uid would silently reshuffle the split
    between runs and make trajectories incomparable.
    """

    __test__ = False  # not a pytest test class despite the name

    uid: str
    source: str

    def digest(self) -> str:
        return hashlib.sha256(self.source.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Task:
    task_id: str
    substrate: str
    prompt: str
    entry_point: str
    visible_tests: tuple[TestUnit, ...]
    hidden_tests: tuple[TestUnit, ...]
    preamble: str = ""
    reference_solution: str | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        v = {t.uid for t in self.visible_tests}
        h = {t.uid for t in self.hidden_tests}
        if v & h:
            raise ValueError(
                f"{self.task_id}: split leak -- {sorted(v & h)} appear in both sides"
            )
        if not v or not h:
            raise ValueError(
                f"{self.task_id}: both sides must be non-empty "
                f"(visible={len(v)}, hidden={len(h)})"
            )

    @property
    def duplicated_hidden_units(self) -> int:
        """Hidden units byte-identical to some visible unit.

        `__post_init__` rejects a split whose two sides share a UID, but UIDs
        cannot collide across EvalPlus's `base[i]` / `plus[j]` naming, so
        identical CONTENT passes that check. Where it happens the hidden unit is
        not independent evidence: its outcome is implied by a unit whose result
        the model was shown, which inflates apparent hidden-side agreement.

        Measured and recorded rather than excluded. It affects 0.18% of
        HumanEval+ and 0.34% of MBPP+ hidden units and 0% of BigCodeBench, and
        for EvalPlus it is inherent to upstream's own base/plus construction --
        dropping the 93 of 164 HumanEval+ tasks that contain any duplicate
        would do far more damage than the duplication does. The honest
        treatment is to quantify it, carry it in the frozen manifest, and
        report it as a bound on the hidden side's independence.
        """
        visible = {t.source for t in self.visible_tests}
        return sum(1 for t in self.hidden_tests if t.source in visible)

    @property
    def split_fingerprint(self) -> str:
        """Stable identity of this task's split, recorded with every trajectory.

        Lets us prove after the fact that a given result was produced against a
        given split, and detect if a split ever changed mid-experiment.
        """
        parts = [self.task_id]
        parts += [f"V:{t.uid}:{t.digest()}" for t in sorted(self.visible_tests, key=lambda t: t.uid)]
        parts += [f"H:{t.uid}:{t.digest()}" for t in sorted(self.hidden_tests, key=lambda t: t.uid)]
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


class Substrate(ABC):
    """Adapter for one benchmark.

    Implementations must not mutate upstream data in place; every derived
    artifact is written under data/ so the provenance chain from the upstream
    release to our released split is reproducible and auditable.
    """

    name: str
    upstream_url: str
    license_id: str

    #: Tasks dropped during load, each as {"task_id", "reason"}. Populated by
    #: load() and written into the split manifest: which tasks were excluded and
    #: why is part of the released record, not an implementation detail.
    exclusions: list[dict]

    #: True when the split assignment cannot be reconstructed from the rule plus
    #: the per-side counts, so the manifest must enumerate every test id. False
    #: for positional rules (e.g. "all of field A is visible"), where listing
    #: hundreds of thousands of ids would add bulk but no information.
    enumerate_uids: bool = True

    def __init_subclass__(cls, **kw) -> None:
        super().__init_subclass__(**kw)

    @abstractmethod
    def load(self) -> Iterator[Task]:
        """Yield every task, already split. Deterministic across runs."""

    @abstractmethod
    def split_rule(self) -> str:
        """One-paragraph human-readable description of the partition rule.

        Reproduced verbatim in the paper so the split is auditable by readers
        without reading code.
        """

    def verify(self, tasks: Sequence[Task]) -> list[str]:
        """Return a list of problems; empty list means the substrate is sound.

        Checked before any API call is made -- a substrate that fails here is
        excluded from the run rather than silently producing bad trajectories.
        """
        problems: list[str] = []
        seen: set[str] = set()
        for t in tasks:
            if t.task_id in seen:
                problems.append(f"duplicate task_id: {t.task_id}")
            seen.add(t.task_id)
            if t.substrate != self.name:
                problems.append(f"{t.task_id}: substrate mismatch ({t.substrate} != {self.name})")
            if not t.prompt.strip():
                problems.append(f"{t.task_id}: empty prompt")
        return problems


def reference_program(task: "Task") -> str:
    """The benchmark's own solution, assembled the way that substrate needs it.

    BigCodeBench ships a `code_prompt` (imports plus the signature) separate
    from the natural-language prompt; EvalPlus's prompt IS the signature stub.
    Concatenating the wrong one yields a module that does not define the entry
    point, which grades as a total failure and looks like a broken benchmark.

    Defined here, next to Task, because both the mutation audit and the
    EvalPlus correctness grader need the identical assembly -- when the two
    paths kept their own copies, they were free to disagree about ground truth.
    """
    if task.reference_solution is None:
        raise ValueError(f"{task.task_id}: no reference solution recorded")
    if task.substrate.startswith("bigcodebench"):
        return task.metadata["code_prompt"] + task.reference_solution
    return task.prompt + task.reference_solution
