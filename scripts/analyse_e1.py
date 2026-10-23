#!/usr/bin/env python
"""Analyse the interleaved A/B confirmation of the post-green wording effect (D39).

Stores e1-sw (353 main-run silent_wrong cells) and e1-sat (118 saturated-probe
cells) hold EXEC-F under wording A (v1, finalise) and wording B (v2, the
control's revision sentence) as two conditions inside each cell, run in a
per-cell randomized order with timestamps. Primary contrasts (Holm family of
two): B minus A in silent_wrong and in saturated. Secondary (nominal): order
effect (B minus A when B ran first vs second), drift checks against the D32
probe's A and B on the same cells, and editing descriptives. Output:
data/audit/e1_confirmation.json. Inference matches analyse.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
from analyse import cluster_bootstrap_ci, holm, load, sign_flip_p  # noqa: E402
from repairloop.store.checkpoint import RunStore  # noqa: E402


def idx(df, arm):
    return df[df.arm == arm].set_index(["task_id", "model"])


def paired(a, b, extra=None):
    common = a.index.intersection(b.index)
    if extra is not None:
        common = common.intersection(extra)
    if len(common) == 0:
        return {"n_pairs": 0}
    d = (a.loc[common, "hidden_all_passed"] - b.loc[common, "hidden_all_passed"]).values.astype(float)
    tasks = np.array([t for t, _ in common])
    lo, hi = cluster_bootstrap_ci(d, tasks)
    return {"n_pairs": int(len(d)), "n_tasks": int(len(np.unique(tasks))),
            "mean_a": round(float(a.loc[common, "hidden_all_passed"].mean()), 4),
            "mean_b": round(float(b.loc[common, "hidden_all_passed"].mean()), 4),
            "d": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p": round(float(sign_flip_p(d, tasks)), 5), "k_discordant": int((d != 0).sum()),
            "k_a_better": int((d > 0).sum()), "k_b_better": int((d < 0).sum())}


def descriptives(run_id, arm):
    n = 0; distinct = []; unchanged = 0; regressed = 0; improved = 0; tokens = []; identical = 0; turns = 0
    for rec in RunStore(ROOT / "runs", run_id).read(strict=True):
        if rec["arm"] != arm:
            continue
        n += 1; ts = rec["turns"]
        distinct.append(len({t["program_sha"] for t in ts}))
        for prev, cur in zip(ts, ts[1:]):
            turns += 1; identical += int(cur["program_sha"] == prev["active_program_sha"])
        dep = [t for t in ts if t["accepted"]][-1]
        unchanged += int(dep["program_sha"] == ts[0]["program_sha"])
        regressed += int(dep["hidden"]["n_passed"] < ts[0]["hidden"]["n_passed"])
        improved += int(dep["hidden"]["n_passed"] > ts[0]["hidden"]["n_passed"])
        tokens.append(rec["total_tokens"])
    if n == 0:
        return {"n": 0}
    return {"n": n, "distinct_programs_median": float(np.median(distinct)),
            "identical_program_turn_share": round(identical / max(turns, 1), 3),
            "deployed_unchanged_from_turn0": round(unchanged / n, 3),
            "hidden_regressed_share": round(regressed / n, 3), "hidden_improved_share": round(improved / n, 3),
            "tokens_mean": round(float(np.mean(tokens)))}


def main():
    out = {"decision": "D39", "strata": {}, "family": [], "missing": []}
    fam_keys, fam_p = [], []
    d32 = {"silent_wrong": ("postgreen-A-sw", "postgreen-B-sw"), "saturated": ("postgreen-A-sat", "postgreen-B-sat")}
    for stratum, run in [("silent_wrong", "e1-sw"), ("saturated", "e1-sat")]:
        if not (ROOT / "runs" / f"{run}.jsonl").exists():
            out["missing"].append(run); continue
        df = load(run); A, B = idx(df, "EXEC-F@v1"), idx(df, "EXEC-F@v2")
        r = paired(B, A)
        order = {}; stamps = {}
        for rec in RunStore(ROOT / "runs", run).read(strict=True):
            order[(rec["task_id"], rec["model"], rec["arm"])] = rec.get("arm_order_position")
            stamps.setdefault(rec["arm"], []).append(rec.get("completed_at"))
        common = B.index.intersection(A.index)
        b_first = [c for c in common if order.get((c[0], c[1], "EXEC-F@v2")) == 0]
        a_first = [c for c in common if order.get((c[0], c[1], "EXEC-F@v2")) != 0]
        import pandas as pd
        # Per-model contrasts and the per-model order allocation: the order was a
        # per-cell seeded draw, not stratified by model, so the two order subgroups
        # can differ in model composition; this records by how much.
        per_model = {}
        for model in sorted({c[1] for c in common}):
            cells = [c for c in common if c[1] == model]
            mi = pd.MultiIndex.from_tuples(cells, names=["task_id", "model"])
            bf = [c for c in cells if c in set(b_first)]; af = [c for c in cells if c not in set(b_first)]
            per_model[model] = {
                "B_minus_A": paired(B, A, mi),
                "B_first_cells": len(bf), "A_first_cells": len(af),
                "B_minus_A_when_B_first": paired(B, A, pd.MultiIndex.from_tuples(bf, names=["task_id", "model"])) if bf else None,
                "B_minus_A_when_A_first": paired(B, A, pd.MultiIndex.from_tuples(af, names=["task_id", "model"])) if af else None}
        res = {"run": run, "B_minus_A": r, "per_model": per_model,
               "note": "paired(x, y) reports x minus y: in B_minus_A blocks mean_a/k_a_better refer to B and mean_b/k_b_better to A",
               "order": {"B_first_cells": len(b_first), "A_first_cells": len(a_first),
                         "B_minus_A_when_B_first": paired(B, A, pd.MultiIndex.from_tuples(b_first, names=["task_id", "model"])) if b_first else None,
                         "B_minus_A_when_A_first": paired(B, A, pd.MultiIndex.from_tuples(a_first, names=["task_id", "model"])) if a_first else None},
               "A": descriptives(run, "EXEC-F@v1"), "B": descriptives(run, "EXEC-F@v2"),
               "window": {k: (min(v), max(v)) for k, v in stamps.items()}}
        a32, b32 = d32[stratum]
        if (ROOT / "runs" / f"{a32}.jsonl").exists():
            res["A_e1_minus_A_d32"] = paired(A, idx(load(a32), "EXEC-F"))
        if (ROOT / "runs" / f"{b32}.jsonl").exists():
            res["B_e1_minus_B_d32"] = paired(B, idx(load(b32), "EXEC-F"))
        out["strata"][stratum] = res; fam_keys.append(stratum); fam_p.append(r["p"])
    if fam_p:
        out["family"] = [{"contrast": f"B_minus_A:{k}", "p": p, "holm_p": round(a, 5)} for k, p, a in zip(fam_keys, fam_p, holm(fam_p))]
    dest = ROOT / "data" / "audit" / "e1_confirmation.json"
    dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))
    if out["missing"]:
        print("MISSING:", out["missing"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
