#!/usr/bin/env python3
"""Main-run contrasts within hidden-suite strength bins (exploratory).

Joins the per-task hidden-suite mutant kill rate (killed / n_mutants from
data/audit/mutation-bigcodebench-full.jsonl; tasks with no mutants have no
kill rate) to the main run's cells and recomputes the four registered
contrasts on hidden_all_passed within kill-rate bins, for the repairable,
silent_wrong and signal_only strata. Two binnings: terciles of the cell-level
kill-rate distribution within each stratum (pandas qcut over the distinct
cells carrying that stratum label; kill rates are discrete, so the bins are
not equal in size and the cut points are reported), and a two-bin split at
kill < 0.5 versus kill >= 0.5. Pairing, the task-clustered percentile
bootstrap (10,000 draws) and the cluster sign-flip permutation p (20,000
draws) are analyse.py's own functions; p-values are nominal, with no
multiplicity correction. Exploratory, post hoc, not pre-registered. Output:
data/audit/killrate_bins.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
from analyse import CLUSTER, contrast, load  # noqa: E402
from repairloop.loop.arms import PLANNED_CONTRASTS  # noqa: E402

STRATA = ["repairable", "silent_wrong", "signal_only"]
NOTE = "exploratory, post hoc, not pre-registered"


def kill_rates():
    out = {}
    for line in (ROOT / "data" / "audit" / "mutation-bigcodebench-full.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["n_mutants"] > 0:
            out[(r["substrate"], r["task_id"])] = r["killed"] / r["n_mutants"]
    return out


def bins_for(sub):
    """Bin labels per cell: within-stratum terciles and the 0.5 split."""
    cells = sub.drop_duplicates(CLUSTER + ["model"])[CLUSTER + ["model", "kill"]]
    terc, edges = pd.qcut(cells["kill"], 3, labels=["T1_low", "T2_mid", "T3_high"], retbins=True)
    cells = cells.assign(tercile=terc.astype(str),
                         half=np.where(cells["kill"] < 0.5, "kill<0.5", "kill>=0.5"))
    return cells, [round(float(e), 4) for e in edges]


def run_contrasts(sub, endpoint="hidden_all_passed"):
    res = []
    for a, b, question in PLANNED_CONTRASTS:
        r = contrast(sub, a, b, endpoint)
        res.append({"a": a, "b": b, "question": question,
                    "mean_a": round(float(sub[sub.arm == a][endpoint].mean()), 4) if (sub.arm == a).any() else None,
                    "mean_b": round(float(sub[sub.arm == b][endpoint].mean()), 4) if (sub.arm == b).any() else None,
                    **r})
    return res


def main():
    df = load("main")
    kr = kill_rates()
    df["kill"] = [kr.get((s, t)) for s, t in zip(df.substrate, df.task_id)]
    cells_all = df.drop_duplicates(CLUSTER + ["model"])
    out = {"note": NOTE, "run": "main", "endpoint": "hidden_all_passed", "method": __doc__.strip(),
           "inference": {"p": "cluster sign-flip permutation, 20000 draws, nominal (no Holm)",
                         "ci": "paired cluster bootstrap, 10000 draws", "cluster": CLUSTER},
           "kill_rate_source": "data/audit/mutation-bigcodebench-full.jsonl, killed / n_mutants, hidden side",
           "tasks_with_kill_rate": int(sum(1 for k in kr)),
           "cells_total": int(len(cells_all)),
           "cells_without_kill_rate": int(cells_all["kill"].isna().sum()),
           "tasks_without_kill_rate": int(cells_all[cells_all["kill"].isna()].task_id.nunique()),
           "strata": {}}
    for st in STRATA:
        sub = df[(df.stratum == st)]
        n_cells_st = len(sub.drop_duplicates(CLUSTER + ["model"]))
        sub = sub.dropna(subset=["kill"])
        cells, edges = bins_for(sub)
        block = {"cells_with_stratum_label": int(n_cells_st),
                 "cells_with_kill_rate": int(len(cells)),
                 "cells_without_kill_rate": int(n_cells_st - len(cells)),
                 "kill_rate_mean": round(float(cells["kill"].mean()), 4),
                 "kill_rate_median": round(float(cells["kill"].median()), 4),
                 "tercile_edges": edges, "tercile_note": "qcut over cells; (edge_i, edge_i+1], first bin closed at the minimum",
                 "terciles": {}, "halves": {}}
        keyed = sub.merge(cells[CLUSTER + ["model", "tercile", "half"]], on=CLUSTER + ["model"], how="left")
        for field, dest in (("tercile", "terciles"), ("half", "halves")):
            for lab, g in keyed.groupby(field):
                block[dest][lab] = {"n_cells": int(len(g.drop_duplicates(CLUSTER + ["model"]))),
                                    "n_tasks": int(g.task_id.nunique()),
                                    "kill_rate_range": [round(float(g["kill"].min()), 4), round(float(g["kill"].max()), 4)],
                                    "contrasts": run_contrasts(g)}
        out["strata"][st] = block
    dest = ROOT / "data" / "audit" / "killrate_bins.json"
    dest.write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
    print(f"cells without kill rate: {out['cells_without_kill_rate']} of {out['cells_total']} "
          f"({out['tasks_without_kill_rate']} tasks)")
    for st, block in out["strata"].items():
        print(f"== {st}: {block['cells_with_kill_rate']} cells with kill rate, {block['cells_without_kill_rate']} without; "
              f"tercile edges {block['tercile_edges']}")
        for dest_key in ("terciles", "halves"):
            for lab, b in block[dest_key].items():
                print(f"  {lab:10s} n_cells {b['n_cells']:4d} n_tasks {b['n_tasks']:4d} kill {b['kill_rate_range']}")
                for c in b["contrasts"]:
                    if not c.get("n_pairs"):
                        print(f"    {c['a']:7s}-{c['b']:7s} no paired data"); continue
                    print(f"    {c['a']:7s}-{c['b']:7s} d={c['estimate']:+.3f} [{c['ci_low']:+.3f},{c['ci_high']:+.3f}] "
                          f"p={c['p']:.4f} pairs={c['n_pairs']} disc={c['n_discordant']} means {c['mean_a']} vs {c['mean_b']}")
    print(f"written: {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
