#!/usr/bin/env python3
"""Supplementary mutation analysis: does the FULL upstream suite kill the
mutants the hidden half missed?

Interprets the BigCodeBench hidden-side score. Every mutant that survived the
hidden side is re-run against the VISIBLE side; a full-suite kill is a kill by
either side. Separates two very different explanations:

  * full-suite score high, hidden-side score low  -> the SPLIT weakens the
    instrument (a design lever we control -- e.g. a smaller visible share)
  * full-suite score also low                     -> the upstream suite itself
    is a weak fault detector (a substrate property to report and model)

Resumable; parallel; parent is the sole writer.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repairloop.grading.mutation import generate_mutants  # noqa: E402
from repairloop.grading.runner import run_bigcodebench_side  # noqa: E402
from repairloop.store.checkpoint import RunStore  # noqa: E402
from repairloop.substrates.bigcodebench import BigCodeBenchHard  # noqa: E402

UP = ROOT / "data" / "upstream"

_TASKS = None  # loaded lazily per process (spawn workers re-import this module)


def _tasks():
    global _TASKS
    if _TASKS is None:
        _TASKS = {
            t.task_id: t
            for t in BigCodeBenchHard(UP / "bigcodebench-hard-v0.1.4.parquet").load()
        }
    return _TASKS


def visible_verdict(item: tuple[str, str]) -> dict:
    task_id, mutant_id = item
    task = _tasks()[task_id]
    program = task.metadata["code_prompt"] + task.reference_solution
    mutant = next(
        m for m in generate_mutants(program, task_id, cap=8) if m.mutant_id == mutant_id
    )
    r = run_bigcodebench_side(task, mutant.source, task.visible_tests, timeout_s=90.0)
    if r.status in ("timeout", "setup_error"):
        verdict = f"killed:{r.status}"
    elif r.failed:
        verdict = "killed:test_failure"
    else:
        verdict = "survived"
    return {"key": mutant_id, "task_id": task_id, "mutant_id": mutant_id,
            "visible_verdict": verdict}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    hidden = [json.loads(l) for l in open(ROOT / "data" / "audit" / "mutation-bigcodebench-hard.jsonl")]
    survivors = [(r["task_id"], mid) for r in hidden for mid in r.get("survived", [])]
    store = RunStore(ROOT / "data" / "audit", "mutation-bcb-visible-side")
    done = store.completed_keys()
    todo = [s for s in survivors if s[1] not in done]
    print(f"{len(survivors)} hidden-side survivors; {len(todo)} to run", flush=True)

    if todo:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(args.workers) as pool:
            for i, rec in enumerate(pool.imap_unordered(visible_verdict, todo)):
                store.append(rec)
                if (i + 1) % 25 == 0:
                    print(f"  [{i + 1}/{len(todo)}]", flush=True)

    verdicts = {r["mutant_id"]: r["visible_verdict"] for r in store.read()}
    n_gen = sum(r["n_mutants"] for r in hidden)
    n_hidden_killed = sum(r["killed"] for r in hidden)
    n_visible_killed_of_survivors = sum(1 for v in verdicts.values() if v.startswith("killed"))
    full = n_hidden_killed + n_visible_killed_of_survivors
    out = {
        "mutants_generated": n_gen,
        "hidden_side_killed": n_hidden_killed,
        "hidden_side_score": round(n_hidden_killed / n_gen, 4),
        "survivors_killed_by_visible_side": n_visible_killed_of_survivors,
        "full_suite_killed": full,
        "full_suite_score": round(full / n_gen, 4),
        "note": "full-suite kill = killed by hidden side OR visible side; "
        "equivalent mutants not identified, so both scores are lower bounds",
    }
    path = ROOT / "data" / "audit" / "mutation_bcb_fullsuite_summary.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True))
    print(json.dumps(out, indent=2))
    print(f"summary written: {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
