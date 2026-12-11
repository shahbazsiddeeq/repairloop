#!/usr/bin/env python3
"""Silently wrong share q by hidden-suite strength (exploratory, post hoc).

q is the share of silent_wrong cells among the cells whose visible side passes
at turn 0 (silent_wrong plus saturated) in the prescreen. A weak hidden suite
can pass a faulty program, which would label a silently wrong cell as
saturated and understate q. This script recomputes q within bands of the
per-task hidden-suite mutant kill rate (killed / n_mutants from
data/audit/mutation-bigcodebench-full.jsonl; tasks with no mutants carry no
kill rate and are reported apart), and on the replication substrates, whose
hidden suites kill over 90% of mutants. It also reports the share of
saturated cells that would have to be undetected faults for q to reach each
break-even of data/audit/mixture_sensitivity.json, holding the repair and
preservation rates fixed. No model call, no regrade. Output:
data/audit/q_by_killrate.json.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "data" / "audit"
BANDS = [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0001)]


def share(cells):
    sw = sum(c["stratum"] == "silent_wrong" for c in cells)
    sat = sum(c["stratum"] == "saturated" for c in cells)
    return {"silent_wrong": sw, "saturated": sat,
            "q": round(sw / (sw + sat), 4) if sw + sat else None}


def main():
    kill = {}
    for line in (AUDIT / "mutation-bigcodebench-full.jsonl").read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            if d["n_mutants"] > 0:
                kill[d["task_id"]] = d["killed"] / d["n_mutants"]
    green = [c for c in json.loads((AUDIT / "prescreen-final_strata.json").read_text())["cells"]
             if c["stratum"] in ("silent_wrong", "saturated")]
    out = {"note": "exploratory, post hoc, not pre-registered; descriptive shares, no inference",
           "main": {"all": share(green),
                    "no_kill_rate": share([c for c in green if c["task_id"] not in kill]),
                    "bands": {}}}
    for lo, hi in BANDS:
        sel = [c for c in green if c["task_id"] in kill and lo <= kill[c["task_id"]] < hi]
        out["main"]["bands"][f"[{lo:.2f},{min(hi, 1.0):.2f}{']' if hi > 1 else ')'}"] = share(sel)
    out["main"]["all_mutants_killed"] = share(
        [c for c in green if kill.get(c["task_id"]) == 1.0])
    ep = json.loads((AUDIT / "prescreen-evalplus_strata.json").read_text())["cells"]
    out["replication"] = {"all": share(ep)}
    for s in ("humanevalplus", "mbppplus"):
        out["replication"][s] = share([c for c in ep if c["substrate"] == s])
    a = out["main"]["all"]
    mix = json.loads((AUDIT / "mixture_sensitivity.json").read_text())["sources"]["sequential_probe_D32"]
    out["saturated_share_undetected_to_reach_break_even"] = {
        k: round((mix[k]["q_star"] * (a["silent_wrong"] + a["saturated"]) - a["silent_wrong"])
                 / a["saturated"], 3) for k in ("A", "B")}
    (AUDIT / "q_by_killrate.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
