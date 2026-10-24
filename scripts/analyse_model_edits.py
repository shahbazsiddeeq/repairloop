"""Per-model edit activity of N and EXEC-F in the main run's silent_wrong cells.

Reads the processed export (data/processed/trajectories.csv and turns.csv) and
prints, for each model and for the N and EXEC-F arms: the share of
trajectories in which any turn changed the program, the mean number of
distinct programs across the six turns, the primary endpoint, and the share of
trajectories whose deployed program passes fewer hidden tests than turn 0.

Usage: python scripts/analyse_model_edits.py [--run main] [--stratum silent_wrong]
"""
from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="main")
    ap.add_argument("--stratum", default="silent_wrong")
    ap.add_argument("--arms", default="N,EXEC-F")
    args = ap.parse_args()
    arms = set(args.arms.split(","))

    with (PROCESSED / "trajectories.csv").open(encoding="utf-8") as fh:
        traj = [r for r in csv.DictReader(fh)
                if r["run"] == args.run and r["stratum_own_label"] == args.stratum and r["arm"] in arms]
    turns: dict[tuple[str, str, str], list[dict]] = collections.defaultdict(list)
    with (PROCESSED / "turns.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["run"] == args.run and r["arm"] in arms:
                turns[(r["task_id"], r["model"], r["arm"])].append(r)

    acc: dict[tuple[str, str], dict[str, float]] = collections.defaultdict(
        lambda: {"n": 0, "edited": 0, "distinct": 0, "endpoint": 0, "hidden_regressed": 0})
    for r in traj:
        ts = sorted(turns[(r["task_id"], r["model"], r["arm"])], key=lambda t: int(t["turn"]))
        shas = [t["program_sha"] for t in ts]
        a = acc[(r["model"], r["arm"])]
        a["n"] += 1
        a["edited"] += any(s != shas[0] for s in shas[1:])
        a["distinct"] += len(set(shas))
        a["endpoint"] += r["hidden_all_passed"].lower() in ("1", "true")
        a["hidden_regressed"] += int(r["deployed_hidden_passed"]) < int(r["turn0_hidden_passed"])

    print(f"run={args.run} stratum={args.stratum}")
    print(f"{'model':12s} {'arm':8s} {'n':>4s} {'edited_any':>10s} {'distinct':>9s} {'endpoint':>9s} {'hid_regr':>9s}")
    for (model, arm), a in sorted(acc.items()):
        n = a["n"] or 1
        print(f"{model:12s} {arm:8s} {a['n']:4d} {a['edited']/n:10.3f} {a['distinct']/n:9.2f} "
              f"{a['endpoint']/n:9.3f} {a['hidden_regressed']/n:9.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
