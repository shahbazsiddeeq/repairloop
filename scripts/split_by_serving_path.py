#!/usr/bin/env python3
"""Move one model's trajectories out of a run log into their own log.

Written for a specific, recorded event: the Anthropic account hit its
configured usage limit 35% of the way through the frontier model's cells, so
that model was re-pointed at the same weights served through OpenRouter. The
already-collected cells were served by a different stack, and a model arm whose
cells come from two serving paths is not one arm -- differences between them
would be attributable to infrastructure rather than to the experiment.

So the direct-served cells are SET ASIDE rather than deleted. They stay a valid
dataset, and they become a serving-path robustness check: the same weights, the
same prompts, two vendors. That comparison is worth reporting.

This rewrites an append-only log, which is normally forbidden. It is done here
because the alternative -- leaving both paths under one model name -- silently
mixes them, and a silent confound is worse than a recorded, reversible edit.
Take a snapshot first; this refuses to run if the destination already exists.

    python scripts/split_by_serving_path.py --run main --model frontier \\
        --into main-frontier-anthropic-direct
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repairloop.store.checkpoint import RunStore  # noqa: E402

RUNS = ROOT / "runs"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--into", required=True)
    ap.add_argument("--note", default="", help="recorded in the destination manifest")
    ap.add_argument("--apply", action="store_true",
                    help="without this, report what would move and change nothing")
    args = ap.parse_args()

    src = RUNS / f"{args.run}.jsonl"
    dst = RUNS / f"{args.into}.jsonl"
    if not src.exists():
        raise SystemExit(f"no such run log: {src}")
    if dst.exists():
        raise SystemExit(f"destination already exists, refusing to overwrite: {dst}")

    records = list(RunStore(RUNS, args.run).read(strict=True))
    moving = [r for r in records if r["model"] == args.model]
    staying = [r for r in records if r["model"] != args.model]

    cells = {(r["task_id"], r["model"]) for r in moving}
    print(f"  {len(records)} trajectories in '{args.run}'")
    print(f"  moving  {len(moving):5d} trajectories ({len(cells)} cells) for model "
          f"{args.model!r}")
    print(f"  keeping {len(staying):5d}")
    if not args.apply:
        print("\n  dry run -- pass --apply to perform the move")
        return 0
    if not moving:
        print("  nothing to move")
        return 0

    # Copy the source aside before touching it, independent of any snapshot.
    backup = src.with_suffix(".jsonl.before-split")
    shutil.copy2(src, backup)

    dst.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in moving))
    RunStore(RUNS, args.into).write_manifest({
        "run_id": args.into,
        "derived_from": args.run,
        "model": args.model,
        "reason": args.note or "separated by serving path",
        "n_trajectories": len(moving),
        "n_cells": len(cells),
    })

    tmp = src.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in staying))
    tmp.replace(src)

    print(f"\n  wrote   {dst.relative_to(ROOT)}  ({len(moving)} trajectories)")
    print(f"  rewrote {src.relative_to(ROOT)}  ({len(staying)} trajectories)")
    print(f"  backup  {backup.relative_to(ROOT)}")
    for name in (args.run, args.into):
        problems = RunStore(RUNS, name).verify()
        print(f"  verify {name}: {'OK' if not problems else problems}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
