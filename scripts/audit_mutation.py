#!/usr/bin/env python3
"""M1 mutation audit: can the HIDDEN suites detect seeded faults?

For each task, single-site mutants of the reference solution are generated
(deterministic; capped at 8) and executed against the hidden side only -- the
hidden suite is the grading instrument, so its fault-detection capability is
what the study's validity rests on. A mutant is KILLED when the hidden side
fails at least one test (BigCodeBench) or produces a different output, crash,
or timeout on at least one hidden input (EvalPlus).

Scores are lower bounds: equivalent mutants are not identified.

Resumable via RunStore; parallel via --workers (parent is the only writer).

    python scripts/audit_mutation.py --workers 8
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repairloop.grading.mutation import generate_mutants  # noqa: E402
from repairloop.grading.runner import (  # noqa: E402
    _LIMITS_PRELUDE,
    _MARKER,
    _parse_marker,
    _run_subprocess,
    run_bigcodebench_side,
)
from repairloop.store.checkpoint import RunStore  # noqa: E402
from repairloop.substrates.base import reference_program  # noqa: E402
from repairloop.substrates.bigcodebench import BigCodeBenchFull, BigCodeBenchHard  # noqa: E402
from repairloop.substrates.evalplus import HumanEvalPlus, MbppPlus  # noqa: E402

UP = ROOT / "data" / "upstream"
SUBSTRATES = {
    "bigcodebench-full": BigCodeBenchFull(UP / "bigcodebench-full-v0.1.4.parquet"),
    "bigcodebench-hard": BigCodeBenchHard(UP / "bigcodebench-hard-v0.1.4.parquet"),
    "humanevalplus": HumanEvalPlus(UP / "HumanEvalPlus-v0.1.10.jsonl.gz"),
    "mbppplus": MbppPlus(UP / "MbppPlus-v0.2.0.jsonl.gz"),
}





# --------------------------------------------------------------------------
# EvalPlus: one subprocess per task compares reference vs every mutant
# --------------------------------------------------------------------------

def _evalplus_mutation_script(ref_program: str, mutant_sources: list[str],
                              entry_point: str, hidden_inputs: list,
                              atol: float, per_case_timeout_ms: int) -> str:
    payload = repr({"mutants": mutant_sources, "inputs": hidden_inputs, "atol": atol})
    driver = textwrap.dedent(f"""
    if __name__ == "__main__":
        import json as _json, signal as _sig, math as _math

        _cfg = eval({payload!r})  # repr round-trip: payload carries tuples/complex that JSON cannot

        def _same(a, b, atol):
            if isinstance(a, float) or isinstance(b, float):
                try:
                    return _math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=max(atol, 1e-9))
                except (TypeError, ValueError):
                    return False
            if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
                return len(a) == len(b) and all(_same(x, y, atol) for x, y in zip(a, b))
            return type(a) is type(b) and a == b

        class _CaseTimeout(Exception):
            pass

        _sig.signal(_sig.SIGALRM, lambda s, f: (_ for _ in ()).throw(_CaseTimeout()))

        def _call(fn, args, ms):
            try:
                _sig.setitimer(_sig.ITIMER_REAL, ms / 1000)
                return ("ok", fn(*args))
            except _CaseTimeout:
                return ("timeout", None)
            except BaseException as e:
                return ("error", type(e).__name__)
            finally:
                _sig.setitimer(_sig.ITIMER_REAL, 0)

        _ref_ns = {{}}
        exec(compile({ref_program!r}, "<ref>", "exec"), _ref_ns)
        _ref_fn = _ref_ns[{entry_point!r}]

        # Reference outputs once; mutants compare against them.
        _expected = []
        for _args in _cfg["inputs"]:
            _expected.append(_call(_ref_fn, _args, {per_case_timeout_ms}))

        _results = []
        for _src in _cfg["mutants"]:
            _ns = {{}}
            try:
                exec(compile(_src, "<mut>", "exec"), _ns)
                _fn = _ns[{entry_point!r}]
            except BaseException:
                _results.append("killed:load")
                continue
            _verdict = "survived"
            for _args, _exp in zip(_cfg["inputs"], _expected):
                _got = _call(_fn, _args, {per_case_timeout_ms})
                if _got[0] != _exp[0]:
                    _verdict = "killed:" + _got[0]
                    break
                if _got[0] == "ok" and not _same(_got[1], _exp[1], _cfg["atol"]):
                    _verdict = "killed:diff"
                    break
            _results.append(_verdict)
        print("{_MARKER}" + _json.dumps({{"results": _results}}))
    """)
    return "\n".join([_LIMITS_PRELUDE, driver])


def audit_task(task) -> dict:
    program = reference_program(task)
    mutants = generate_mutants(program, task.task_id, cap=8)
    base = {
        "key": f"{task.substrate}::{task.task_id}",
        "task_id": task.task_id,
        "substrate": task.substrate,
        "n_mutants": len(mutants),
    }
    if not mutants:
        return {**base, "status": "no_mutants", "killed": 0, "survived": [], "detail": {}}

    detail: dict[str, str] = {}
    if task.substrate.startswith("bigcodebench"):
        for m in mutants:
            r = run_bigcodebench_side(task, m.source, task.hidden_tests, timeout_s=90.0)
            if r.status in ("timeout", "setup_error"):
                detail[m.mutant_id] = f"killed:{r.status}"
            elif r.failed:
                detail[m.mutant_id] = "killed:test_failure"
            else:
                detail[m.mutant_id] = "survived"
    else:
        from repairloop.substrates.evalplus_coercion import mbpp_deserialize_inputs

        hidden_inputs = [json.loads(u.source) for u in task.hidden_tests]
        if task.substrate == "mbppplus":
            # Same coercion the runner applies: JSON stand-ins back to the
            # intended tuple/set/complex types, per upstream's own table.
            # Applied here in the parent (types survive the repr-embedding
            # below) rather than inside the script.
            hidden_inputs = mbpp_deserialize_inputs(task.task_id, hidden_inputs)
        script = _evalplus_mutation_script(
            program, [m.source for m in mutants], task.entry_point,
            hidden_inputs, float(task.metadata.get("atol") or 0), 2000,
        )
        status, stdout, _stderr, _dt = _run_subprocess(script, timeout_s=300.0)
        parsed = _parse_marker(stdout)
        if status != "ok" or parsed is None:
            # The comparison harness itself failed; report and move on --
            # never silently score it.
            return {**base, "status": f"harness_{status}", "killed": 0,
                    "survived": [m.mutant_id for m in mutants], "detail": {}}
        for m, verdict in zip(mutants, parsed["results"]):
            detail[m.mutant_id] = verdict

    survived = [k for k, v in detail.items() if v == "survived"]
    return {
        **base,
        "status": "ok",
        "killed": sum(1 for v in detail.values() if v.startswith("killed")),
        "survived": survived,
        "detail": detail,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--substrate", choices=sorted(SUBSTRATES), default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    names = [args.substrate] if args.substrate else list(SUBSTRATES)
    overall: dict[str, dict] = {}

    for name in names:
        sub = SUBSTRATES[name]
        store = RunStore(ROOT / "data" / "audit", f"mutation-{name}")
        done = store.completed_keys()
        tasks = list(sub.load())
        if args.limit:
            tasks = tasks[: args.limit]
        todo = [t for t in tasks if f"{t.substrate}::{t.task_id}" not in done]
        print(f"\n=== {name}: {len(tasks)} tasks ({len(done)} audited, {len(todo)} to run) ===", flush=True)

        if args.workers > 1 and todo:
            import multiprocessing as mp

            with mp.get_context("spawn").Pool(args.workers) as pool:
                for i, rec in enumerate(pool.imap_unordered(audit_task, todo)):
                    store.append(rec)
                    if rec["survived"] or (i + 1) % 25 == 0:
                        print(f"  [{i + 1}/{len(todo)}] {rec['task_id']}: "
                              f"{rec['killed']}/{rec['n_mutants']} killed", flush=True)
        else:
            for i, task in enumerate(todo):
                rec = audit_task(task)
                store.append(rec)
                if rec["survived"] or (i + 1) % 25 == 0:
                    print(f"  [{i + 1}/{len(todo)}] {rec['task_id']}: "
                          f"{rec['killed']}/{rec['n_mutants']} killed", flush=True)

        recs = [r for r in store.read() if r.get("substrate") == name]
        gen = sum(r["n_mutants"] for r in recs)
        killed = sum(r["killed"] for r in recs)
        no_mut = sum(1 for r in recs if r["status"] == "no_mutants")
        tasks_with_survivors = sum(1 for r in recs if r["survived"])
        overall[name] = {
            "tasks": len(recs),
            "tasks_without_mutable_sites": no_mut,
            "mutants_generated": gen,
            "mutants_killed": killed,
            "mutation_score": round(killed / gen, 4) if gen else None,
            "tasks_with_surviving_mutants": tasks_with_survivors,
        }
        print(f"  score: {killed}/{gen} = "
              f"{100 * killed / gen if gen else 0:.1f}% killed "
              f"({tasks_with_survivors} task(s) with survivors, {no_mut} without mutable sites)", flush=True)

    out = ROOT / "data" / "audit" / "mutation_audit_summary.json"
    out.write_text(json.dumps(overall, indent=2, sort_keys=True))
    print(f"\nsummary written: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
