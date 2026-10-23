#!/usr/bin/env python3
"""Measure run-to-run variance of turn-0 generation, per model.

Settles an otherwise unresolvable argument. Some current frontier models reject
the `temperature` parameter and must run at provider-default sampling; older
ones still accept `temperature=0`. The question is what that costs.

It cannot be answered from documentation, because temperature 0 does not
deliver determinism anyway. So measure the quantity that actually matters: not
whether the TEXT differs between runs, but whether the GRADED OUTCOME does.
Text churn that leaves the pass counts identical costs the study nothing;
outcome churn lands directly on the primary endpoint and eats statistical power.

    python scripts/measure_variance.py --config configs/models-candidates.json \\
        --tasks 8 --repeats 3
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from repairloop.loop.driver import RepairLoop, sha  # noqa: E402
from repairloop.store.checkpoint import RunStore  # noqa: E402
from repairloop.util.env import load_dotenv, require  # noqa: E402
from run_experiment import SUBSTRATES, build_models, grade_side  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--substrate", default="bigcodebench-full")
    ap.add_argument("--tasks", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--sample-seed", type=int, default=20260817)
    ap.add_argument("--run-id", default="variance")
    args = ap.parse_args()

    load_dotenv()
    config = json.loads(args.config.read_text())
    models = build_models(config, dry_run=False)
    require(*{m.api_key_env for m in models if hasattr(m, "api_key_env")})

    tasks = list(SUBSTRATES[args.substrate]().load())
    rng = random.Random(f"{args.sample_seed}:variance")
    tasks = sorted(rng.sample(tasks, args.tasks), key=lambda t: t.task_id)

    store = RunStore(ROOT / "runs", args.run_id)
    store.write_manifest({
        "purpose": "turn-0 run-to-run variance per model",
        "models": [m.describe() for m in models],
        "substrate": args.substrate, "tasks": args.tasks, "repeats": args.repeats,
    })
    loop = RepairLoop(grade_side=grade_side, horizon=0)
    done = store.completed_keys()

    for task in tasks:
        for model in models:
            for rep in range(args.repeats):
                key = f"{task.task_id}::{model.name}::{rep}"
                if key in done:
                    continue
                program, completion = loop.initial_program(task, model)
                vis = grade_side(task, program, task.visible_tests)
                hid = grade_side(task, program, task.hidden_tests)
                store.append({
                    "key": key, "task_id": task.task_id, "model": model.name, "rep": rep,
                    "program_sha": sha(program),
                    "visible_passed": len(vis.passed), "visible_total": len(task.visible_tests),
                    "hidden_passed": len(hid.passed), "hidden_total": len(task.hidden_tests),
                    "tokens": completion.total_tokens,
                })
                print(f"  {task.task_id:20s} {model.name:11s} rep{rep} "
                      f"vis {len(vis.passed)}/{len(task.visible_tests)} "
                      f"hid {len(hid.passed)}/{len(task.hidden_tests)}", flush=True)

    # ---- report -------------------------------------------------------
    recs = list(store.read())
    print(f"\n{'='*66}\nRUN-TO-RUN VARIANCE ({len(recs)} generations)\n")
    by_model = defaultdict(lambda: defaultdict(list))
    for r in recs:
        by_model[r["model"]][r["task_id"]].append(r)

    for model, tasks_map in sorted(by_model.items()):
        n_tasks = len(tasks_map)
        identical_text = sum(1 for reps in tasks_map.values()
                             if len({x["program_sha"] for x in reps}) == 1)
        stable_hidden = sum(1 for reps in tasks_map.values()
                            if len({x["hidden_passed"] for x in reps}) == 1)
        stable_visible = sum(1 for reps in tasks_map.values()
                             if len({x["visible_passed"] for x in reps}) == 1)
        # Spread of the hidden pass RATE within a task, averaged over tasks:
        # the direct estimate of noise on the primary endpoint.
        spreads = []
        for reps in tasks_map.values():
            rates = [x["hidden_passed"] / max(x["hidden_total"], 1) for x in reps]
            spreads.append(max(rates) - min(rates))
        print(f"  {model}")
        print(f"    identical program text : {identical_text}/{n_tasks} tasks")
        print(f"    stable VISIBLE outcome : {stable_visible}/{n_tasks}")
        print(f"    stable HIDDEN outcome  : {stable_hidden}/{n_tasks}  <- the endpoint")
        print(f"    mean within-task hidden-rate spread: {statistics.mean(spreads):.3f} "
              f"(max {max(spreads):.3f})")
        print(f"    tokens/generation: {statistics.mean([x['tokens'] for r in tasks_map.values() for x in r]):,.0f}")
        print()

    print("Reading: text churn that leaves the hidden outcome stable costs nothing.")
    print("A low 'stable HIDDEN outcome' count is what erodes statistical power.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
