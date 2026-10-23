#!/usr/bin/env python
"""Export the processed experimental dataset as CSV, one row per trajectory
and one row per turn, for every run store under runs/.

Trajectory rows: identifiers (run, substrate, task, model, arm), the turn-0
stratum label the trajectory carries, turn-0 and deployed grades on both
sides, hidden-all-pass and joint (visible and hidden) success, rejections,
deployed turn, program hashes, and token spend. Turn rows: per-turn program
hash, acceptance, gate reason, both-side grades, and the failing visible
test identifiers. Program text and feedback text are not repeated here; they
are in the run stores (runs/<run>.jsonl) keyed by the same identifiers and
hashes, so a row can be joined back to the exact program and prompt.

    python scripts/export_processed.py --out data/processed
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from repairloop.analysis.outcomes import eligibility_stratum  # noqa: E402
from repairloop.store.checkpoint import RunStore  # noqa: E402


def side(t: dict, name: str) -> tuple[int, int, bool]:
    s = t[name]
    return s["n_passed"], s["n_passed"] + s["n_failed"], bool(s["all_passed"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--skip-run", action="append", default=[], metavar="RUN_ID",
                    help="leave this run store out of the export (for example a run still in progress)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    runs = sorted(p.stem for p in (ROOT / "runs").glob("*.jsonl")
                  if not p.name.endswith(".manifest.json") and p.stem not in set(a.skip_run))
    traj_path, turn_path = a.out / "trajectories.csv", a.out / "turns.csv"
    with traj_path.open("w", newline="") as ft, turn_path.open("w", newline="") as fu:
        wt = csv.writer(ft); wu = csv.writer(fu)
        wt.writerow(["run", "substrate", "task_id", "model", "arm", "stratum_own_label",
                     "turn0_visible_passed", "turn0_visible_total", "turn0_hidden_passed", "turn0_hidden_total",
                     "deployed_turn", "deployed_visible_passed", "deployed_visible_total",
                     "deployed_hidden_passed", "deployed_hidden_total", "hidden_all_passed", "joint_all_passed",
                     "n_rejected", "turn0_program_sha", "deployed_program_sha", "tokens_turn0", "tokens_feedback_turns"])
        wu.writerow(["run", "task_id", "model", "arm", "turn", "accepted", "gate_reason", "program_sha",
                     "visible_passed", "visible_total", "visible_status", "hidden_passed", "hidden_total",
                     "hidden_status", "failing_visible_tests", "prompt_tokens", "completion_tokens", "finish_reason", "served_by"])
        n = 0
        for run in runs:
            for r in RunStore(ROOT / "runs", run).read(strict=True):
                if "turns" not in r:
                    continue
                turns = r["turns"]; t0 = turns[0]
                acc = [t for t in turns if t.get("accepted")]; dep = acc[-1]
                v0p, v0t, _ = side(t0, "visible"); h0p, h0t, _ = side(t0, "hidden")
                vdp, vdt, vall = side(dep, "visible"); hdp, hdt, hall = side(dep, "hidden")
                tok0 = t0.get("prompt_tokens", 0) + t0.get("completion_tokens", 0)
                tokf = sum(t.get("prompt_tokens", 0) + t.get("completion_tokens", 0) for t in turns if t["turn"] >= 1)
                wt.writerow([run, r["substrate"], r["task_id"], r["model"], r["arm"], eligibility_stratum(r),
                             v0p, v0t, h0p, h0t, dep["turn"], vdp, vdt, hdp, hdt, int(hall), int(hall and vall),
                             sum(1 for t in turns if not t.get("accepted")), t0["program_sha"], dep["program_sha"], tok0, tokf])
                for t in turns:
                    vp, vt, _ = side(t, "visible"); hp, ht, _ = side(t, "hidden")
                    wu.writerow([run, r["task_id"], r["model"], r["arm"], t["turn"], int(bool(t.get("accepted"))),
                                 t.get("gate_reason") or "", t["program_sha"], vp, vt, t["visible"].get("status", ""),
                                 hp, ht, t["hidden"].get("status", ""), ";".join(dict(t.get("visible_failures") or {}).keys()),
                                 t.get("prompt_tokens", 0), t.get("completion_tokens", 0), t.get("finish_reason", ""), t.get("served_by", "")])
                n += 1
            print(f"{run}: done", flush=True)
    print(f"wrote {traj_path} and {turn_path}: {n} trajectories from {len(runs)} runs")


if __name__ == "__main__":
    main()
