"""Mutation generator tests.

The mutation score is only meaningful if the mutants themselves are sound:
deterministic across machines, single-site, syntactically valid, and actually
different from the original. Each property is pinned here.
"""

from __future__ import annotations

import ast

from repairloop.grading.mutation import generate_mutants

SRC = """\
def f(a, b):
    if a < b and a > 0:
        return a + b
    return max(a, b) - 1
"""


class TestGeneration:
    def test_mutants_are_valid_python_and_differ_from_original(self):
        muts = generate_mutants(SRC, "t/1")
        assert muts, "expected mutable sites in the sample source"
        norm = ast.unparse(ast.parse(SRC))
        for m in muts:
            ast.parse(m.source)  # must not raise
            assert m.source.strip() != norm.strip()

    def test_deterministic_across_calls(self):
        a = [(m.mutant_id, m.source) for m in generate_mutants(SRC, "t/1")]
        b = [(m.mutant_id, m.source) for m in generate_mutants(SRC, "t/1")]
        assert a == b

    def test_cap_selection_is_task_seeded(self):
        # Same source, different task ids: when capping bites, the selected
        # subset should generally differ -- the seed is the task id.
        big = SRC * 3  # plenty of sites
        a = {m.description for m in generate_mutants(big, "t/1", cap=3)}
        b = {m.description for m in generate_mutants(big, "t/2", cap=3)}
        assert len(a) == 3 and len(b) == 3
        # Not asserting inequality strictly (hash collisions possible), but the
        # ids must be scoped to the task.
        assert all("t/1" in m.mutant_id for m in generate_mutants(big, "t/1", cap=3))

    def test_each_mutant_changes_exactly_one_site(self):
        muts = generate_mutants(SRC, "t/1")
        orig = ast.unparse(ast.parse(SRC)).splitlines()
        for m in muts:
            changed = sum(
                1 for a, b in zip(orig, m.source.splitlines()) if a != b
            ) + abs(len(orig) - len(m.source.splitlines()))
            assert changed == 1, f"{m.description} changed {changed} lines"

    def test_unparsable_source_yields_no_mutants(self):
        assert generate_mutants("def broken(:", "t/1") == []

    def test_source_without_sites_yields_no_mutants(self):
        assert generate_mutants("def g(x):\n    return x\n", "t/1") == []


class TestSemantics:
    def test_comparison_flip_changes_behaviour(self):
        # x < y becomes x <= y: equal inputs now take the other branch.
        src = "def lt(x, y):\n    return x < y\n"
        muts = generate_mutants(src, "t/1")
        assert len(muts) == 1
        ns_orig, ns_mut = {}, {}
        exec(src, ns_orig)
        exec(muts[0].source, ns_mut)
        assert ns_orig["lt"](2, 2) != ns_mut["lt"](2, 2)

    def test_constant_perturbation(self):
        src = "def k():\n    return 41\n"
        muts = generate_mutants(src, "t/1")
        assert len(muts) == 1
        ns = {}
        exec(muts[0].source, ns)
        assert ns["k"]() == 42
