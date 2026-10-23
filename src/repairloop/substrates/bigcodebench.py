"""BigCodeBench-Hard adapter.

Upstream ships one `unittest.TestCase` class per task whose `test_*` methods are
independently runnable, so a visible/hidden split needs no new tests written by
us -- we only partition what already exists. That matters for validity: authoring
replacement tests would introduce our own judgement into the ground truth, which
is the thing the study is trying to measure against.

Methods are located with the `ast` module rather than by pattern matching, so a
method containing a nested function, a decorator, or a string that looks like a
definition is still bounded correctly.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from typing import Iterator

from .base import Substrate, Task, TestUnit

#: Fixed at the pinned upstream revision; recorded in every run manifest.
UPSTREAM_VERSION = "v0.1.4"

#: Excluded by the reference audit (data/audit/): the task's own reference
#: fails its own tests under the pinned grading environment, so it cannot
#: serve as ground truth. Full failure records in references-*.jsonl.
AUDIT_EXCLUSIONS = {
    "BigCodeBench/101": "network-dependent reference: loads the Boston housing "
    "dataset from a live URL (lib.stat.cmu.edu); nondeterministic ground truth",
    "BigCodeBench/590": "network-dependent reference: fetches en.wikibooks.org "
    "live; observed HTTP 403 -- outcome depends on a third-party server",
    "BigCodeBench/1020": "reference/test inconsistency on empty-response "
    "handling: behaviour depends on chardet version; hidden test "
    "test_get_data_with_empty_response fails on the reference itself",
    "BigCodeBench/177": "hidden tests assert exact word-frequency outputs that "
    "depend on NLTK tokenizer model-data versions; reference fails its own "
    "tests under the pinned environment",
}


def _digest_rank(task_id: str, name: str) -> str:
    """Stable pseudo-random ordering key for one test method.

    Assigning by *declaration order* would risk correlating the split with how
    the suite was authored -- upstream tests often run simple cases first, so
    the visible half could be systematically easier than the hidden half and
    inflate the measured overfitting gap. Ordering by digest removes that
    correlation while staying deterministic across runs and machines.
    """
    return hashlib.sha256(f"{task_id}::{name}".encode("utf-8")).hexdigest()


class BigCodeBenchHard(Substrate):
    name = "bigcodebench-hard"
    upstream_url = "https://huggingface.co/datasets/bigcode/bigcodebench-hard"
    license_id = "Apache-2.0"

    def __init__(self, parquet_path: str | Path) -> None:
        self.parquet_path = Path(parquet_path)
        self.exclusions: list[dict] = []

    def split_rule(self) -> str:
        return (
            "Each task's unittest.TestCase methods are located by AST parse. The "
            "methods are ordered by SHA-256 of 'task_id::method_name' -- a "
            "deterministic ordering uncorrelated with declaration order, so the "
            "visible half is not systematically easier than the hidden half. The "
            "first floor(n/2) methods in that order become the visible set and the "
            "remainder become the hidden set, so the hidden set is never smaller "
            "than the visible one. Module-level imports and helpers, and any "
            "setUp/tearDown, are duplicated into both sides so each runs "
            "standalone. Tasks with fewer than two test methods cannot be split "
            "and are excluded."
        )

    # ---- parsing -------------------------------------------------------

    @staticmethod
    def _segment(test_src: str, node: ast.AST) -> str:
        """Full source of a def/class INCLUDING its decorators, dedented.

        `ast.get_source_segment` starts at the `def` line, silently dropping
        decorators -- and 157 methods in BigCodeBench-Hard are decorated
        (mostly `@patch`), so a decorator-less extraction produces methods whose
        mock arguments are never injected and which crash on execution.
        """
        lines = test_src.splitlines()
        start = min(
            [d.lineno for d in getattr(node, "decorator_list", [])] + [node.lineno]
        )
        raw = lines[start - 1 : node.end_lineno]
        indent = node.col_offset
        out = []
        for ln in raw:
            if ln[:indent].strip() == "":
                out.append(ln[indent:])
            else:  # line is less indented than the node (shouldn't happen); keep as-is
                out.append(ln)
        return "\n".join(out)

    @staticmethod
    def _parse_suite(test_src: str) -> tuple[str, list[tuple[str, str]]]:
        """Split a task's test module into (preamble, [(method_name, source)]).

        The preamble is everything outside the TestCase body -- imports, helper
        functions, fixtures -- plus setUp/tearDown, which every method needs.
        """
        tree = ast.parse(test_src)
        lines = test_src.splitlines()

        class_node = None
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and any(
                isinstance(m, ast.FunctionDef) and m.name.startswith("test")
                for m in node.body
            ):
                class_node = node
                break
        if class_node is None:
            return test_src, []

        methods: list[tuple[str, str]] = []
        keep_in_class: list[ast.stmt] = []
        for member in class_node.body:
            if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if member.name.startswith("test"):
                    methods.append((member.name, BigCodeBenchHard._segment(test_src, member)))
                    continue
            keep_in_class.append(member)

        # Preamble = everything before the class, the class header (with any
        # class decorators), and every non-test member -- fixtures, helper
        # methods, class attributes -- since any test may depend on them.
        class_start = min(
            [d.lineno for d in class_node.decorator_list] + [class_node.lineno]
        ) - 1
        header = "\n".join(lines[:class_start])
        class_decorators = "".join(
            f"@{ast.unparse(d)}\n" for d in class_node.decorator_list
        )
        class_header = f"class {class_node.name}(" + ", ".join(
            ast.unparse(b) for b in class_node.bases
        ) + "):"
        kept_src = "\n".join(
            "    " + BigCodeBenchHard._segment(test_src, m).replace("\n", "\n    ")
            for m in keep_in_class
            if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Assign))
        )
        preamble = "\n".join(
            x for x in [header, class_decorators + class_header, kept_src] if x.strip()
        )
        return preamble, methods

    # ---- loading -------------------------------------------------------

    def load(self) -> Iterator[Task]:
        import pandas as pd
        from collections import Counter

        self.exclusions = []
        df = pd.read_parquet(self.parquet_path)
        for _, row in df.iterrows():
            task_id = str(row["task_id"])
            audit_ex = getattr(self, "_audit_exclusions", AUDIT_EXCLUSIONS)
            if task_id in audit_ex:
                self.exclusions.append(
                    {"task_id": task_id, "reason": "reference_audit",
                     "detail": audit_ex[task_id]}
                )
                continue
            preamble, methods = self._parse_suite(str(row["test"]))

            # Upstream defect guard: two methods sharing a name means the later
            # definition shadows the earlier one, so upstream silently runs
            # fewer tests than it appears to. Splitting such a suite is
            # ill-defined -- if both copies land on the same side one vanishes
            # again -- so the task is excluded and recorded.
            dupes = [n for n, c in Counter(n for n, _ in methods).items() if c > 1]
            if dupes:
                self.exclusions.append(
                    {
                        "task_id": task_id,
                        "reason": "shadowed_test_methods",
                        "detail": f"duplicate method name(s) in upstream suite: {sorted(dupes)}",
                    }
                )
                continue

            if len(methods) < 2:
                # Excluded rather than patched: a task we cannot split cannot
                # contribute to the overfitting measurement.
                self.exclusions.append(
                    {
                        "task_id": task_id,
                        "reason": "unsplittable",
                        "detail": f"only {len(methods)} test method(s); need >= 2",
                    }
                )
                continue

            ordered = sorted(methods, key=lambda m: _digest_rank(task_id, m[0]))
            n_visible = len(ordered) // 2
            visible = tuple(TestUnit(uid=n, source=s) for n, s in ordered[:n_visible])
            hidden = tuple(TestUnit(uid=n, source=s) for n, s in ordered[n_visible:])

            yield Task(
                task_id=task_id,
                substrate=self.name,
                prompt=str(row["complete_prompt"]),
                entry_point=str(row["entry_point"]),
                visible_tests=visible,
                hidden_tests=hidden,
                preamble=preamble,
                reference_solution=str(row["canonical_solution"]),
                metadata={
                    "upstream_version": UPSTREAM_VERSION,
                    "libs": str(row.get("libs", "")),
                    "code_prompt": str(row.get("code_prompt", "")),
                    "n_visible": len(visible),
                    "n_hidden": len(hidden),
                },
            )


class BigCodeBenchFull(BigCodeBenchHard):
    """The full 1140-task BigCodeBench release.

    Preferred over the 148-task Hard subset as the primary substrate. The
    reason is statistical resolution rather than difficulty: with ~148 tasks a
    per-task binary endpoint cannot resolve the effect sizes this study is
    looking for, and after screening for usable strata the surviving N shrinks
    further. The full split leaves roughly an order of magnitude more tasks,
    which is what makes the planned per-arm contrasts estimable.

    Everything else -- the AST split rule, digest ordering, exclusion handling
    -- is inherited unchanged, so the two splits stay directly comparable and
    Hard remains available as a difficulty-stratified robustness view.

    Note: AUDIT_EXCLUSIONS was derived from auditing the Hard subset; the full
    split must be re-audited before use, since its additional tasks have never
    been through the reference/mutation checks.
    """

    name = "bigcodebench-full"
    upstream_url = "https://huggingface.co/datasets/bigcode/bigcodebench"

    def __init__(self, parquet_path) -> None:
        super().__init__(parquet_path)
        # The generated list is UNIONED with the inherited one, never
        # substituted for it.
        #
        # This previously read "the Hard subset's four are a subset of them, so
        # the generated list is authoritative" and replaced the inherited dict.
        # That was false, and false for a circular reason: audit_references.py
        # enumerates tasks THROUGH the substrate, which had already dropped
        # those four, so they were never audited on the full side and could not
        # appear in a list generated from that audit. All four were silently
        # re-admitted into the 1100-task primary substrate -- including
        # BigCodeBench/101 and /590, whose references fetch live third-party
        # websites, so their grading depended on the network.
        #
        # Union, not replacement, is also the safe default in general: an
        # exclusion is evidence that a task is unusable, and evidence from a
        # narrower audit does not stop applying because a broader audit did not
        # happen to re-derive it.
        from .bcb_full_exclusions import EXCLUSIONS

        self._audit_exclusions = {**AUDIT_EXCLUSIONS, **EXCLUSIONS}
