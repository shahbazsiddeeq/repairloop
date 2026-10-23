"""Deterministic AST mutation of reference solutions.

Purpose: validate that the HIDDEN test suites actually detect faults. A hidden
suite that cannot kill seeded defects would silently under-measure overfitting
-- a repair could break real behaviour without the grade moving. The mutation
score (killed / generated) is reported per substrate as evidence of
fault-detection capability.

Scores are lower bounds: some mutants may be semantically equivalent to the
original (undetectable by any test), and we make no attempt to prove
equivalence. Prior work reports the same way.

Operators are the classic minimal set -- comparison flips, arithmetic swaps,
boolean operator swaps, constant perturbations, boolean negation. Deliberately
small: the question is "does the suite notice when behaviour changes", not
"survive a state-of-the-art mutation campaign".

Determinism: mutants are enumerated in AST-visit order and, when capped,
selected by seeded hash of (task_id, site index) -- the same mutants are
generated on every machine, so the reported score is reproducible.
"""

from __future__ import annotations

import ast
import copy
import hashlib
from dataclasses import dataclass

_CMP_SWAP = {
    ast.Lt: ast.LtE, ast.LtE: ast.Lt,
    ast.Gt: ast.GtE, ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
}
_BIN_SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add}
_BOOL_SWAP = {ast.And: ast.Or, ast.Or: ast.And}


@dataclass(frozen=True)
class Mutant:
    mutant_id: str
    description: str
    source: str


class _SiteCollector(ast.NodeVisitor):
    """Enumerate every mutable site in visit order."""

    def __init__(self) -> None:
        self.sites: list[tuple[ast.AST, str]] = []

    def visit_Compare(self, node: ast.Compare) -> None:
        for op in node.ops:
            if type(op) in _CMP_SWAP:
                self.sites.append((node, f"cmp:{type(op).__name__}"))
                break
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if type(node.op) in _BIN_SWAP:
            self.sites.append((node, f"bin:{type(node.op).__name__}"))
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        if type(node.op) in _BOOL_SWAP:
            self.sites.append((node, f"bool:{type(node.op).__name__}"))
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, bool):
            self.sites.append((node, "const:bool"))
        elif isinstance(node.value, int) and not isinstance(node.value, bool):
            self.sites.append((node, f"const:int:{node.value}"))
        self.generic_visit(node)


class _Mutator(ast.NodeTransformer):
    """Apply exactly one mutation, at site number `target`."""

    def __init__(self, target: int) -> None:
        self.target = target
        self.index = -1
        self.applied: str | None = None

    def _hit(self, label: str) -> bool:
        self.index += 1
        if self.index == self.target and self.applied is None:
            self.applied = label
            return True
        return False

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if any(type(op) in _CMP_SWAP for op in node.ops):
            if self._hit("cmp"):
                node.ops = [
                    _CMP_SWAP[type(op)]() if type(op) in _CMP_SWAP else op
                    for op in node.ops
                ]
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if type(node.op) in _BIN_SWAP:
            if self._hit("bin"):
                node.op = _BIN_SWAP[type(node.op)]()
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        if type(node.op) in _BOOL_SWAP:
            if self._hit("bool"):
                node.op = _BOOL_SWAP[type(node.op)]()
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, bool):
            if self._hit("const-bool"):
                return ast.copy_location(ast.Constant(value=not node.value), node)
        elif isinstance(node.value, int):
            if self._hit("const-int"):
                return ast.copy_location(ast.Constant(value=node.value + 1), node)
        return node


def generate_mutants(source: str, task_id: str, cap: int = 8) -> list[Mutant]:
    """All single-site mutants of `source`, deterministically capped at `cap`.

    Returns [] when the source does not parse or has no mutable site (e.g. a
    pure pass-through body); callers report those tasks as 'no mutants'
    rather than counting them into the score.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    collector = _SiteCollector()
    collector.visit(tree)
    n_sites = len(collector.sites)
    if n_sites == 0:
        return []

    chosen = range(n_sites)
    if n_sites > cap:
        # Seeded, order-free selection: hash rank per site index.
        ranked = sorted(
            chosen,
            key=lambda i: hashlib.sha256(f"{task_id}::site{i}".encode()).hexdigest(),
        )
        chosen = sorted(ranked[:cap])

    mutants: list[Mutant] = []
    for i in chosen:
        mut = _Mutator(target=i)
        new_tree = mut.visit(copy.deepcopy(tree))
        if mut.applied is None:
            continue
        ast.fix_missing_locations(new_tree)
        try:
            new_src = ast.unparse(new_tree)
        except Exception:
            continue
        if new_src.strip() == ast.unparse(tree).strip():
            continue  # mutation was a no-op textually; skip rather than dilute
        label = collector.sites[i][1]
        mutants.append(
            Mutant(
                mutant_id=f"{task_id}::m{i}",
                description=f"site {i} ({label}) -> {mut.applied}",
                source=new_src,
            )
        )
    return mutants
