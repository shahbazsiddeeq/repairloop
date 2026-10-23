#!/usr/bin/env python3
"""Turn-0 prescreen: find which (task, model) cells can carry the experiment.

Why this exists. The pilot measured a severe ceiling on BigCodeBench-Hard: of
30 (task, model) cells, 20 already passed every visible test at turn 0 and 22
already passed every hidden test. Running all five arms on such a cell spends
five trajectories to observe an endpoint that cannot move.

Turn 0 is generated ONCE per (task, model) and shared by every arm, and it is
about one sixth of a trajectory's tokens. So generating turn 0 across a large
pool, keeping the cells that can actually carry signal, and only then running
the five-arm loop converts the ceiling from a power problem into a sampling
problem -- at a fraction of the cost of discovering it after the fact.

The screen is pre-registered as `analysable` (visible failure OR hidden
headroom) and its output is a stratum label per cell, so the paper states
exactly which population each estimate describes.

    python scripts/prescreen.py --config configs/pilot.json --tasks 120
"""

from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repairloop.analysis.outcomes import eligibility_stratum  # noqa: E402
from repairloop.loop.driver import RepairLoop, sha  # noqa: E402
from repairloop.store.checkpoint import RunStore  # noqa: E402
from repairloop.util.env import load_dotenv, require  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run_experiment import SUBSTRATES, build_models, grade_side  # noqa: E402


_WORKER = {}


def _init_worker(config: dict, substrate_name: str) -> None:
    """One model client, loop and task table per worker process."""
    load_dotenv()
    _WORKER["models"] = {m.name: m for m in build_models(config, dry_run=False)}
    _WORKER["loop"] = RepairLoop(grade_side=grade_side, horizon=0)
    _WORKER["tasks"] = {t.task_id: t for t in SUBSTRATES[substrate_name]().load()}


def _screen_job(job: tuple) -> dict | None:
    task_id, model_name = job
    try:
        return screen_cell(_WORKER["loop"], _WORKER["tasks"][task_id],
                           _WORKER["models"][model_name])
    except Exception as exc:
        # One unscreenable cell must not take the sweep down with it; the cell
        # is simply absent from the screen and the run reports how many.
        return {"_failed": f"{task_id}/{model_name}: {type(exc).__name__}: {exc}"[:200]}


def screen_cell(loop: RepairLoop, task, model) -> dict:
    """Generate turn 0 for one (task, model) and classify it."""
    program, completion = loop.initial_program(task, model)
    vis = grade_side(task, program, task.visible_tests)
    hid = grade_side(task, program, task.hidden_tests)

    # Shaped like a one-turn trajectory so the same stratum logic applies here
    # and in the analysis -- one definition, not two that can drift.
    pseudo = {
        "turns": [{
            "turn": 0,
            "visible": {"n_passed": len(vis.passed), "n_failed": len(vis.failed),
                        "all_passed": vis.all_passed, "status": vis.status},
            "hidden": {"n_passed": len(hid.passed), "n_failed": len(hid.failed),
                       "all_passed": hid.all_passed, "status": hid.status},
            "accepted": True,
        }]
    }
    return {
        "key": f"{task.substrate}::{task.task_id}::{model.name}",
        "task_id": task.task_id,
        "substrate": task.substrate,
        "model": model.name,
        "turn0_sha": sha(program),
        "turn0_program": program,
        "split_fingerprint": task.split_fingerprint,
        "visible": pseudo["turns"][0]["visible"],
        "hidden": pseudo["turns"][0]["hidden"],
        "stratum": eligibility_stratum(pseudo),
        "tokens": completion.total_tokens,
        "finish_reason": completion.finish_reason,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--tasks", type=int, default=None, help="sample size per substrate")
    ap.add_argument("--sample-seed", type=int, default=20260817)
    ap.add_argument("--substrate", action="append", dest="substrates", choices=sorted(SUBSTRATES))
    ap.add_argument("--run-id", default="prescreen")
    ap.add_argument("--budget-tokens", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel workers over (task, model) cells; the parent "
                         "remains the sole writer to the run store")
    args = ap.parse_args()

    loaded = load_dotenv()
    if loaded:
        print(f"loaded {len(loaded)} key(s) from .env")
    config = json.loads(args.config.read_text())
    models = build_models(config, dry_run=False)
    require(*{m.api_key_env for m in models if hasattr(m, "api_key_env")})

    substrate_names = args.substrates or config.get("substrates") or ["mbppplus"]
    store = RunStore(ROOT / "runs", args.run_id)
    store.write_manifest({
        "run_id": args.run_id,
        "purpose": "turn-0 prescreen; no repair turns are run",
        "models": [m.describe() for m in models],
        "substrates": substrate_names,
        "task_limit": args.tasks,
        "sample_seed": args.sample_seed,
        "screen_definition": "analysable = visible failure OR hidden headroom",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })

    loop = RepairLoop(grade_side=grade_side, horizon=0)
    done = store.completed_keys()
    spent = 0

    for sub_name in substrate_names:
        substrate = SUBSTRATES[sub_name]()
        tasks = list(substrate.load())
        if args.tasks and args.tasks < len(tasks):
            rng = random.Random(f"{args.sample_seed}:{sub_name}")
            tasks = sorted(rng.sample(tasks, args.tasks), key=lambda t: t.task_id)
        print(f"\n=== prescreen {sub_name}: {len(tasks)} tasks x {len(models)} models ===", flush=True)

        jobs = [(task.task_id, model.name)
                for task in tasks for model in models
                if f"{task.substrate}::{task.task_id}::{model.name}" not in done]
        print(f"  {len(jobs)} cell(s) outstanding", flush=True)

        if args.workers > 1 and jobs:
            # Same contract as run_experiment: workers only COMPUTE, the parent
            # is the sole writer, so the append-only log keeps one writer.
            n_failed = 0
            with mp.get_context("spawn").Pool(
                    processes=args.workers, initializer=_init_worker,
                    initargs=(config, sub_name)) as pool:
                for i, rec in enumerate(pool.imap_unordered(_screen_job, jobs), 1):
                    if rec is None or "_failed" in (rec or {}):
                        n_failed += 1
                        print(f"  screen failed: {(rec or {}).get('_failed')}", flush=True)
                        continue
                    store.append(rec)
                    spent += rec["tokens"]
                    if i % 25 == 0:
                        print(f"  [{i}/{len(jobs)}] {spent:,} tokens", flush=True)
                    if args.budget_tokens and spent >= args.budget_tokens:
                        print("  budget ceiling reached -- stopping cleanly", flush=True)
                        pool.terminate()
                        break
            if n_failed:
                print(f"  {n_failed} cell(s) could not be screened", flush=True)
        else:
            for i, (task_id, model_name) in enumerate(jobs, 1):
                if args.budget_tokens and spent >= args.budget_tokens:
                    print("  budget ceiling reached -- stopping cleanly", flush=True)
                    break
                task = next(t for t in tasks if t.task_id == task_id)
                model = next(m for m in models if m.name == model_name)
                rec = screen_cell(loop, task, model)
                store.append(rec)
                spent += rec["tokens"]
                if i % 20 == 0:
                    print(f"  [{i}/{len(jobs)}] {task_id} {model_name}: {rec['stratum']}",
                          flush=True)

    # Report the strata: this table is what decides how many tasks the full run
    # needs, and it goes into the paper's sampling description.
    recs = list(store.read())
    print(f"\n{'='*64}\nSTRATA ({len(recs)} cells screened)")
    for sub in sorted({r["substrate"] for r in recs}):
        for mod in sorted({r["model"] for r in recs if r["substrate"] == sub}):
            cells = [r for r in recs if r["substrate"] == sub and r["model"] == mod]
            c = collections.Counter(r["stratum"] for r in cells)
            usable = c["repairable"] + c["silent_wrong"]
            print(f"\n  {sub} / {mod}  (n={len(cells)})")
            for name in ("repairable", "silent_wrong", "signal_only", "saturated"):
                print(f"    {name:14s} {c[name]:4d}  ({100*c[name]/max(len(cells),1):5.1f}%)")
            print(f"    -> analysable (screen passes): {usable} "
                  f"({100*usable/max(len(cells),1):.1f}%)")

    out = ROOT / "data" / "audit" / f"{args.run_id}_strata.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"cells": [{k: v for k, v in r.items() if k != "turn0_program"} for r in recs]},
        indent=2, sort_keys=True))
    print(f"\nwritten: {out.relative_to(ROOT)}  |  tokens spent: {spent:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
