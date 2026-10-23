"""Smoke and behaviour tests for the analysis and audit scripts.

These scripts produce numbers and figures that go into the paper, so a silent
break in one is a silent break in a result. Each test pins the behaviour that
would be indistinguishable from success if it regressed.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestExclusionReasons:
    """A reason must name a cause, not restate the exclusion criterion."""

    def setup_method(self):
        self.mod = _load("build_exclusions")

    def test_missing_dependency_is_named(self):
        rec = {"sides": {"visible": {"failed": {},
                                     "stderr_tail": "ModuleNotFoundError: No module named 'blake3'"},
                         "hidden": {"failed": {}}}}
        assert "blake3" in self.mod._reason(rec)
        assert "unmet dependency" in self.mod._reason(rec)

    def test_network_failure_is_named(self):
        rec = {"sides": {"visible": {"failed": {"test_a": "URLError: timed out"}},
                         "hidden": {"failed": {}}}}
        assert "network-dependent" in self.mod._reason(rec)

    def test_plain_assertion_names_the_test_and_the_message(self):
        rec = {"sides": {"visible": {"failed": {}},
                         "hidden": {"failed": {"test_case_5": "AssertionError: 1 != 2"}}}}
        got = self.mod._reason(rec)
        assert "test_case_5" in got and "1 != 2" in got
        # The old generic string was the whole problem.
        assert got != "reference fails its own tests under the pinned environment"


class TestGapNullHalving:
    def setup_method(self):
        self.mod = _load("audit_gap_null")

    @staticmethod
    def _task(n_hidden: int):
        from repairloop.substrates.base import Task, TestUnit

        return Task(
            task_id="t/1", substrate="stub", prompt="p", entry_point="f",
            visible_tests=(TestUnit(uid="v0", source="a"),),
            hidden_tests=tuple(TestUnit(uid=f"h{i}", source=str(i))
                               for i in range(n_hidden)),
        )

    def test_halves_are_disjoint_and_cover_everything(self):
        task = self._task(9)
        a, b = self.mod.halve(task)
        assert not ({u.uid for u in a} & {u.uid for u in b})
        assert {u.uid for u in a} | {u.uid for u in b} == {u.uid for u in task.hidden_tests}

    def test_halving_is_deterministic(self):
        task = self._task(9)
        assert [u.uid for u in self.mod.halve(task)[0]] == \
               [u.uid for u in self.mod.halve(task)[0]]

    def test_split_is_not_positional(self):
        # A positional halve would put h0..h3 in one side. Upstream suites order
        # simple cases first, so a positional split manufactures exactly the
        # difficulty offset this script exists to measure.
        task = self._task(9)
        a, _ = self.mod.halve(task)
        assert [u.uid for u in a] != [f"h{i}" for i in range(4)]


class TestPromptAudit:
    """The audit must fail loudly, and must not pass vacuously."""

    def setup_method(self):
        self.mod = _load("audit_prompts")

    def test_suspicious_vocabulary_list_covers_the_obvious_words(self):
        for word in ("hidden", "held-out"):
            assert any(word in s for s in self.mod.SUSPICIOUS)


class TestFigureColours:
    def setup_method(self):
        self.mod = _load("make_figures")

    def test_every_arm_has_a_fixed_colour(self):
        from repairloop.loop.arms import ARMS

        for arm in ARMS:
            assert arm.key in self.mod.ARM_COLOUR

    def test_colours_are_distinct(self):
        # A repeated hue silently merges two arms in every figure.
        vals = list(self.mod.ARM_COLOUR.values())
        assert len(set(vals)) == len(vals)

    def test_gated_arm_differs_from_its_ungated_partner(self):
        c = self.mod.ARM_COLOUR
        assert c["EXEC-F"] != c["EXEC-G"]
        assert c["ALL-F"] != c["ALL-G"]
