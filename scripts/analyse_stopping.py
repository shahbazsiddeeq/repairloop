#!/usr/bin/env python
"""Simulate realistic stopping policies on the stored trajectories.

The experiment fixes K=5 turns for causal cleanliness, but deployed agents
stop. A reviewer asked what the results mean under a realistic policy, and
the stored trajectories answer it without any new API call: every turn's
accepted program and both-side grades are on disk, so a stopping rule is a
row-selection, not a rerun.

Policies simulated per trajectory:
  fixed-K        the paper's endpoint: last ACCEPTED turn (baseline).
  stop-on-green  deploy the first ACCEPTED program whose visible side passes
                 everything (turn 0 included); if none, the last accepted.
                 This is the policy real repair loops approximate.
  stop-on-stall  deploy at the first turn whose accepted program is
                 byte-identical to the previous accepted one (the loop is
                 spinning); if none, the last accepted.

For each (arm, stratum): endpoint under each policy, mean stop turn, and
mean feedback-turn tokens actually spent up to the stop.

Output: data/audit/stopping_policy_<run>.json and a printed table.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyse import load  # noqa: E402  (per-trajectory stratum, same as paper)
from repairloop.store.checkpoint import RunStore  # noqa: E402


def simulate(rec: dict) -> dict:
    turns = rec["turns"]
    accepted = [t for t in turns if t.get("accepted")]
    assert accepted, "turn 0 is always accepted"

    def outcome(t):
        return int(bool(t["hidden"]["all_passed"]))

    def tokens_until(turn_no):
        # Feedback-turn spend only; the shared turn 0 is excluded, as in the
        # paper's per-arm accounting.
        return sum(t.get("prompt_tokens", 0) + t.get("completion_tokens", 0)
                   for t in turns if 1 <= t["turn"] <= turn_no)

    fixed = accepted[-1]

    green = next((t for t in accepted if t["visible"]["all_passed"]), fixed)

    stall = fixed
    for prev, cur in zip(accepted, accepted[1:]):
        if cur.get("program_sha") == prev.get("program_sha"):
            stall = cur
            break

    return {
        "fixed": (outcome(fixed), fixed["turn"], tokens_until(5)),
        "green": (outcome(green), green["turn"], tokens_until(green["turn"])),
        "stall": (outcome(stall), stall["turn"], tokens_until(stall["turn"])),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="main")
    args = ap.parse_args()

    strata = {(r.task_id, r.model, r.arm): r.stratum
              for r in load(args.run).itertuples()}

    agg: dict = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    for rec in RunStore(ROOT / "runs", args.run).read(strict=True):
        stratum = strata.get((rec["task_id"], rec["model"], rec["arm"]))
        if stratum is None:
            continue
        sim = simulate(rec)
        for pol, (ok, turn, tok) in sim.items():
            a = agg[(stratum, rec["arm"])][pol]
            a[0] += ok
            a[1] += turn
            a[2] += tok
            a[3] += 1

    out = {"run": args.run, "policies": ["fixed", "green", "stall"],
           "cells": {}}
    print(f"STOPPING-POLICY SIMULATION — run '{args.run}'")
    print(f"{'stratum':14s}{'arm':8s}" + "".join(
        f"{p+'  pass/turn/ktok':>26s}" for p in ("fixed", "green", "stall")))
    for (stratum, arm) in sorted(agg):
        row = {}
        line = f"{stratum:14s}{arm:8s}"
        for pol in ("fixed", "green", "stall"):
            ok, turn, tok, n = agg[(stratum, arm)][pol]
            row[pol] = {"endpoint": round(ok / n, 4),
                        "mean_stop_turn": round(turn / n, 2),
                        "mean_feedback_tokens": round(tok / n),
                        "n": n}
            line += f"{ok/n:12.3f}/{turn/n:4.1f}/{tok/n/1000:6.1f}"
        out["cells"][f"{stratum}::{arm}"] = row
        print(line)

    dest = ROOT / "data" / "audit" / f"stopping_policy_{args.run}.json"
    dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("\nwritten:", dest.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
