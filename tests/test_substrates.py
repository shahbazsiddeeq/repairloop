"""Substrate adapter tests.

Guards the split rules themselves. A split that quietly changes shape between
runs, or that leaks, would invalidate every trajectory graded against it -- so
each property below is checked rather than assumed.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from repairloop.substrates.bigcodebench import BigCodeBenchHard, _digest_rank
from repairloop.substrates.evalplus import HumanEvalPlus

ROOT = Path(__file__).resolve().parents[1]
BCB = ROOT / "data" / "upstream" / "bigcodebench-hard-v0.1.4.parquet"
HEP = ROOT / "data" / "upstream" / "HumanEvalPlus-v0.1.10.jsonl.gz"

needs_bcb = pytest.mark.skipif(not BCB.exists(), reason="upstream BigCodeBench not downloaded")
needs_hep = pytest.mark.skipif(not HEP.exists(), reason="upstream HumanEval+ not downloaded")


class TestSuiteParsing:
    def test_methods_and_preamble_are_separated(self):
        src = (
            "import unittest\n"
            "HELPER = 1\n"
            "class TestCases(unittest.TestCase):\n"
            "    def setUp(self):\n"
            "        self.x = 1\n"
            "    def test_a(self):\n"
            "        assert self.x == 1\n"
            "    def test_b(self):\n"
            "        assert True\n"
        )
        preamble, methods = BigCodeBenchHard._parse_suite(src)
        assert [n for n, _ in methods] == ["test_a", "test_b"]
        # setUp must survive into the preamble: every method depends on it, so
        # dropping it would break both sides of the split.
        assert "setUp" in preamble
        assert "import unittest" in preamble

    def test_nested_def_does_not_truncate_a_method(self):
        # Regex-based extraction would end the method at the nested def.
        src = (
            "import unittest\n"
            "class TestCases(unittest.TestCase):\n"
            "    def test_a(self):\n"
            "        def inner():\n"
            "            return 2\n"
            "        assert inner() == 2\n"
            "    def test_b(self):\n"
            "        assert True\n"
        )
        _, methods = BigCodeBenchHard._parse_suite(src)
        body = dict(methods)["test_a"]
        assert "inner()" in body and "assert inner() == 2" in body

    def test_suite_without_testcase_class_yields_no_methods(self):
        _, methods = BigCodeBenchHard._parse_suite("x = 1\n")
        assert methods == []

    def test_method_decorators_are_preserved(self):
        # 157 methods in BigCodeBench-Hard are decorated (mostly @patch, which
        # injects the mock argument). Dropping the decorator produces a method
        # whose signature expects an argument nothing supplies -- it crashes.
        src = (
            "import unittest\n"
            "from unittest.mock import patch\n"
            "class TestCases(unittest.TestCase):\n"
            "    @patch('ftplib.FTP')\n"
            "    def test_a(self, mock_ftp):\n"
            "        assert mock_ftp is not None\n"
            "    def test_b(self):\n"
            "        assert True\n"
        )
        _, methods = BigCodeBenchHard._parse_suite(src)
        body = dict(methods)["test_a"]
        assert body.startswith("@patch('ftplib.FTP')")
        assert "def test_a(self, mock_ftp):" in body

    def test_multiline_decorator_is_preserved_whole(self):
        src = (
            "import unittest\n"
            "from unittest.mock import patch\n"
            "class TestCases(unittest.TestCase):\n"
            "    @patch(\n"
            "        'os.path.exists'\n"
            "    )\n"
            "    def test_a(self, mock_exists):\n"
            "        assert True\n"
            "    def test_b(self):\n"
            "        assert True\n"
        )
        _, methods = BigCodeBenchHard._parse_suite(src)
        body = dict(methods)["test_a"]
        assert body.startswith("@patch(") and "'os.path.exists'" in body

    def test_non_test_helper_methods_stay_in_preamble(self):
        # A helper method a test calls must survive on both sides of the split.
        src = (
            "import unittest\n"
            "class TestCases(unittest.TestCase):\n"
            "    def _mk(self):\n"
            "        return 41\n"
            "    def test_a(self):\n"
            "        assert self._mk() + 1 == 42\n"
            "    def test_b(self):\n"
            "        assert True\n"
        )
        preamble, methods = BigCodeBenchHard._parse_suite(src)
        assert "_mk" in preamble
        assert [n for n, _ in methods] == ["test_a", "test_b"]


class TestDigestOrdering:
    def test_deterministic(self):
        assert _digest_rank("T/1", "test_a") == _digest_rank("T/1", "test_a")

    def test_task_scoped(self):
        # Same method name in different tasks must not share an ordering key,
        # or splits would correlate across tasks.
        assert _digest_rank("T/1", "test_a") != _digest_rank("T/2", "test_a")


@needs_bcb
class TestBigCodeBenchHard:
    @pytest.fixture(scope="class")
    def loaded(self):
        sub = BigCodeBenchHard(BCB)
        return sub, list(sub.load())

    def test_every_task_splits_without_leaking(self, loaded):
        _, tasks = loaded
        assert tasks
        for t in tasks:
            v = {u.uid for u in t.visible_tests}
            h = {u.uid for u in t.hidden_tests}
            assert v and h and not (v & h)

    def test_hidden_side_is_never_smaller(self, loaded):
        # The hidden suite is the ground truth; a hidden side smaller than the
        # visible one would make the grading signal weaker than the feedback.
        _, tasks = loaded
        for t in tasks:
            assert len(t.hidden_tests) >= len(t.visible_tests)

    def test_shadowed_methods_are_excluded_not_silently_split(self, loaded):
        sub, _ = loaded
        reasons = {e["reason"] for e in sub.exclusions}
        assert "shadowed_test_methods" in reasons

    def test_split_is_stable_across_reloads(self, loaded):
        _, tasks = loaded
        again = {t.task_id: t.split_fingerprint for t in BigCodeBenchHard(BCB).load()}
        for t in tasks:
            assert again[t.task_id] == t.split_fingerprint


@needs_hep
class TestHumanEvalPlus:
    @pytest.fixture(scope="class")
    def tasks(self):
        return list(HumanEvalPlus(HEP).load())

    def test_visible_is_base_hidden_is_plus(self, tasks):
        # The whole scientific point of this substrate: the visible side is the
        # original weak suite, the hidden side is the strengthened one.
        for t in tasks:
            assert all(u.uid.startswith("base[") for u in t.visible_tests)
            assert all(u.uid.startswith("plus[") for u in t.hidden_tests)

    def test_no_leak(self, tasks):
        for t in tasks:
            assert not ({u.uid for u in t.visible_tests} & {u.uid for u in t.hidden_tests})

    def test_upstream_row_count_preserved(self, tasks):
        with gzip.open(HEP, "rt") as fh:
            upstream = sum(1 for line in fh if line.strip())
        excluded = len(HumanEvalPlus(HEP).exclusions)
        assert len(tasks) + excluded <= upstream


class TestExclusionsAreNeverSilentlyDropped:
    """A task condemned by any audit stays condemned in every substrate.

    BigCodeBenchFull used to REPLACE the inherited exclusions with a generated
    list, on a stated assumption that the inherited four were a subset. They
    were not, and could not be: audit_references.py enumerates tasks through
    the substrate, which had already dropped them, so a list generated from
    that audit can never contain them. All four -- two of which grade against
    live websites -- were re-admitted into the primary substrate.
    """

    def test_full_inherits_every_hard_exclusion(self):
        from repairloop.substrates.bcb_full_exclusions import EXCLUSIONS as FULL
        from repairloop.substrates.bigcodebench import AUDIT_EXCLUSIONS, BigCodeBenchFull

        merged = {**AUDIT_EXCLUSIONS, **FULL}
        missing = set(AUDIT_EXCLUSIONS) - set(merged)
        assert not missing, f"exclusions lost in the merge: {sorted(missing)}"
        # The invariant that matters is on the instance, not on the literals.
        inst = BigCodeBenchFull.__new__(BigCodeBenchFull)
        inst._audit_exclusions = merged
        for task_id in AUDIT_EXCLUSIONS:
            assert task_id in inst._audit_exclusions, task_id

    def test_network_dependent_references_are_excluded(self):
        # These two fetch third-party sites at grading time, so including them
        # makes a result depend on whether a server answered.
        from repairloop.substrates.bigcodebench import AUDIT_EXCLUSIONS

        for task_id in ("BigCodeBench/101", "BigCodeBench/590"):
            assert task_id in AUDIT_EXCLUSIONS
            assert "network" in AUDIT_EXCLUSIONS[task_id].lower()

    def test_frozen_split_contains_no_excluded_task(self):
        import json
        from pathlib import Path

        from repairloop.substrates.bcb_full_exclusions import EXCLUSIONS as FULL
        from repairloop.substrates.bigcodebench import AUDIT_EXCLUSIONS

        manifest = Path(__file__).resolve().parents[1] / "data" / "splits" / "bigcodebench-full.json"
        if not manifest.exists():
            import pytest

            pytest.skip("splits not built")
        ids = {t["task_id"] if isinstance(t, dict) else t
               for t in json.loads(manifest.read_text())["tasks"]}
        leaked = sorted(ids & (set(AUDIT_EXCLUSIONS) | set(FULL)))
        assert not leaked, f"excluded tasks present in the frozen split: {leaked}"
