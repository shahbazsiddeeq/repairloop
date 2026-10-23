#!/usr/bin/env python3
"""M1 reference audit: does every task's own reference solution execute cleanly
against BOTH sides of its split?

A task whose reference fails its own tests cannot serve as ground truth: any
model graded on it inherits the defect. Failures here become documented
exclusions, not silent noise. (ClassEval, which we rejected, ships four such
tasks -- this audit is how we guarantee we ship zero.)

Resumable: results append to a RunStore, so a crash or interrupt resumes where
it left off.

    python scripts/audit_references.py            # audit everything
    python scripts/audit_references.py --substrate bigcodebench-hard
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repairloop.grading.runner import (  # noqa: E402
    run_bigcodebench_side,
    run_evalplus_side_execution,
)
from repairloop.store.checkpoint import RunStore  # noqa: E402
from repairloop.substrates.bigcodebench import BigCodeBenchFull, BigCodeBenchHard  # noqa: E402
from repairloop.substrates.evalplus import HumanEvalPlus, MbppPlus  # noqa: E402

UP = ROOT / "data" / "upstream"
SUBSTRATES = {
    "bigcodebench-full": BigCodeBenchFull(UP / "bigcodebench-full-v0.1.4.parquet"),
    "bigcodebench-hard": BigCodeBenchHard(UP / "bigcodebench-hard-v0.1.4.parquet"),
    "humanevalplus": HumanEvalPlus(UP / "HumanEvalPlus-v0.1.10.jsonl.gz"),
    "mbppplus": MbppPlus(UP / "MbppPlus-v0.2.0.jsonl.gz"),
}


def reference_program(task) -> str:
    """Assemble the runnable reference from upstream's pieces."""
    if task.substrate.startswith("bigcodebench"):
        # code_prompt = imports + signature; reference_solution = the body.
        return task.metadata["code_prompt"] + task.reference_solution
    # EvalPlus: prompt = signature + docstring; canonical_solution = the body.
    return task.prompt + task.reference_solution


def audit_task(task) -> dict:
    if task.substrate.startswith("bigcodebench"):
        run = lambda units: run_bigcodebench_side(  # noqa: E731
            task, reference_program(task), units, timeout_s=90.0
        )
    else:
        run = lambda units: run_evalplus_side_execution(  # noqa: E731
            task, reference_program(task), units, timeout_s=300.0,
            per_case_timeout_ms=10_000,
        )
    sides = {}
    for side_name, units in (("visible", task.visible_tests), ("hidden", task.hidden_tests)):
        r = run(units)
        sides[side_name] = {
            "status": r.status,
            "n_passed": len(r.passed),
            "n_failed": len(r.failed),
            "failed": r.failed,
            "duration_s": round(r.duration_s, 2),
            "stderr_tail": r.stderr_tail if r.failed or r.status != "ok" else "",
        }
    clean = all(s["status"] == "ok" and s["n_failed"] == 0 for s in sides.values())
    return {
        "key": f"{task.substrate}::{task.task_id}",
        "task_id": task.task_id,
        "substrate": task.substrate,
        "split_fingerprint": task.split_fingerprint,
        "reference_clean": clean,
        "sides": sides,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--substrate", choices=sorted(SUBSTRATES), default=None)
    ap.add_argument("--limit", type=int, default=None, help="audit only the first N tasks (smoke run)")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel audit workers; results are still appended by "
                    "this parent process only, preserving the store's "
                    "single-writer invariant")
    ap.add_argument("--retry-dirty", action="store_true",
                    help="drop existing NOT-clean records first so those tasks "
                    "re-run (used after fixing a harness/environment defect "
                    "that misreported them). The store is normally append-only; "
                    "this explicit flag is the one sanctioned rewrite, and it "
                    "never touches clean records.")
    args = ap.parse_args()

    names = [args.substrate] if args.substrate else list(SUBSTRATES)
    overall: dict[str, dict] = {}

    for name in names:
        sub = SUBSTRATES[name]
        store = RunStore(ROOT / "data" / "audit", f"references-{name}")
        if args.retry_dirty and store.log_path.exists():
            kept = [r for r in store.read() if r.get("reference_clean")]
            dropped = len(list(store.read())) - len(kept)
            if dropped:
                tmp = store.log_path.with_suffix(".rewrite")
                with open(tmp, "w", encoding="utf-8") as fh:
                    for r in kept:
                        fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
                tmp.replace(store.log_path)
                print(f"  retry-dirty: dropped {dropped} not-clean record(s) for re-audit")
        done = store.completed_keys()
        tasks = list(sub.load())
        if args.limit:
            tasks = tasks[: args.limit]
        todo = [t for t in tasks if f"{t.substrate}::{t.task_id}" not in done]

        print(f"\n=== {name}: {len(tasks)} tasks ({len(done)} already audited, {len(todo)} to run) ===", flush=True)
        if args.workers > 1 and todo:
            import multiprocessing as mp

            with mp.get_context("spawn").Pool(args.workers) as pool:
                for i, rec in enumerate(pool.imap_unordered(audit_task, todo)):
                    store.append(rec)
                    if not rec["reference_clean"] or (i + 1) % 25 == 0:
                        flag = "ok" if rec["reference_clean"] else "FAIL"
                        print(f"  [{i + 1}/{len(todo)}] {rec['task_id']}: {flag}", flush=True)
        else:
            for i, task in enumerate(todo):
                rec = audit_task(task)
                store.append(rec)
                if not rec["reference_clean"] or (i + 1) % 25 == 0:
                    flag = "ok" if rec["reference_clean"] else "FAIL"
                    print(f"  [{i + 1}/{len(todo)}] {task.task_id}: {flag}", flush=True)

        # Summarise from the store, so the numbers describe the durable record.
        recs = [r for r in store.read() if r.get("substrate") == name]
        n = len(recs)
        clean = sum(1 for r in recs if r["reference_clean"])
        dirty = [r for r in recs if not r["reference_clean"]]
        overall[name] = {"total": n, "clean": clean, "dirty": [r["task_id"] for r in dirty]}
        print(f"  summary: {clean}/{n} references clean ({100 * clean / max(n, 1):.1f}%)")
        for r in dirty:
            reasons = set()
            for s in r["sides"].values():
                if s["status"] != "ok":
                    reasons.add(s["status"])
                reasons.update(list(s["failed"].values())[:1])
            print(f"    - {r['task_id']}: {', '.join(sorted(reasons))[:160]}")

    out = ROOT / "data" / "audit" / "reference_audit_summary.json"
    out.write_text(json.dumps(overall, indent=2, sort_keys=True))
    print(f"\nsummary written: {out.relative_to(ROOT)}")
    ok = all(v["clean"] / max(v["total"], 1) >= 0.95 for v in overall.values())
    print("PASS -- >=95% clean on every substrate" if ok else "ATTENTION -- below the 95% bar somewhere")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
