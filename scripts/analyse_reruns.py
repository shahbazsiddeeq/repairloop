#!/usr/bin/env python
"""Analyse the harness-corrected reruns (decisions D36 and D37).

D36: ALL-F and EXEC-F rerun with --newline-fix on the main-run silent_wrong
cells (newline-sw), the replication silent_wrong cells (newline-ep), and ALL-F
alone on the saturated-probe cells (newline-sat, paired with the post-green
probe's same-day EXEC-F, postgreen-A-sat). Primary contrast ALL-F(fixed) minus
EXEC-F(same day) in main silent_wrong; Holm family of two with the replication
member. Nominal: ALL-F(fixed) minus ALL-F(original), pooled estimate, saturated
breakage, share of visible-passing turns with a clean static block.

D37: EXEC-F and EXEC-G rerun with --aligned-feedback and --shuffle-arm-order on
the replication silent_wrong cells (aligned-ep-sw) and the main-run signal_only
cells (aligned-so). Nominal contrasts with intervals: EXEC-G(aligned) minus
EXEC-F(same day); drift checks against the original arms; rejection counts.

Inference matches analyse.py. Output: data/audit/reruns_d36_d37.json. Missing
stores are named so a partial invocation cannot present itself as complete.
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


def idx(df, arm, stratum=None):
    d = df[df.arm == arm]
    if stratum:
        d = d[d.stratum == stratum]
    return d.set_index(["task_id", "model"])


def paired(a, b):
    common = a.index.intersection(b.index)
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
    n = 0; clean = 0; passing = 0; distinct = []; regressed = 0; improved = 0; rejections = 0; identical = 0; turns = 0
    for rec in RunStore(ROOT / "runs", run_id).read(strict=True):
        if rec["arm"] != arm:
            continue
        n += 1
        ts = rec["turns"]
        distinct.append(len({t["program_sha"] for t in ts}))
        for prev, cur in zip(ts, ts[1:]):
            turns += 1
            identical += int(cur["program_sha"] == prev["active_program_sha"])
            if cur["feedback_text"].startswith("All visible tests pass."):
                passing += 1
                clean += int("No style, complexity, or security findings." in cur["feedback_text"])
            rejections += int(not cur["accepted"])
        dep = [t for t in ts if t["accepted"]][-1]
        regressed += int(dep["hidden"]["n_passed"] < ts[0]["hidden"]["n_passed"])
        improved += int(dep["hidden"]["n_passed"] > ts[0]["hidden"]["n_passed"])
    if n == 0:
        return {"n": 0}
    return {"n": n, "distinct_programs_median": float(np.median(distinct)),
            "identical_program_turn_share": round(identical / max(turns, 1), 3),
            "visible_passing_turns": passing, "clean_static_share_of_passing_turns": round(clean / max(passing, 1), 3),
            "hidden_regressed_share": round(regressed / n, 3), "hidden_improved_share": round(improved / n, 3),
            "rejections": rejections}


def main():
    out = {"D36": {}, "D37": {}, "missing": []}
    have = lambda r: (ROOT / "runs" / f"{r}.jsonl").exists()
    main_df = load("main"); ep_df = load("evalplus"); sat_df = load("saturated-probe")

    # ---- D36
    fam_keys, fam_p = [], []
    for key, run, base, stratum in [("main_silent_wrong", "newline-sw", main_df, "silent_wrong"),
                                    ("replication_silent_wrong", "newline-ep", ep_df, "silent_wrong")]:
        if not have(run):
            out["missing"].append(run); continue
        df = load(run)
        allf, execf = idx(df, "ALL-F"), idx(df, "EXEC-F")
        r = paired(allf, execf)
        out["D36"][key] = {"run": run, "ALLF_fixed_minus_EXECF_sameday": r,
                           "ALLF_fixed_minus_ALLF_original": paired(allf, idx(base, "ALL-F", stratum)),
                           "EXECF_new_minus_EXECF_original": paired(execf, idx(base, "EXEC-F", stratum)),
                           "original_ALLF_minus_EXECF": paired(idx(base, "ALL-F", stratum), idx(base, "EXEC-F", stratum)),
                           "ALL-F": descriptives(run, "ALL-F"), "EXEC-F": descriptives(run, "EXEC-F")}
        fam_keys.append(key); fam_p.append(r["p"])
    if fam_p:
        adj = holm(fam_p)
        out["D36"]["family"] = [{"contrast": k, "p": p, "holm_p": round(a, 5)} for k, p, a in zip(fam_keys, fam_p, adj)]
    if have("newline-rep"):
        df = load("newline-rep"); df = df[df.stratum == "repairable"]
        allf, execf = idx(df, "ALL-F"), idx(df, "EXEC-F")
        out["D36"]["repairable_subsample"] = {
            "run": "newline-rep", "ALLF_fixed_minus_EXECF_sameday": paired(allf, execf),
            "ALLF_fixed_minus_ALLF_original": paired(allf, idx(main_df, "ALL-F", "repairable")),
            "EXECF_new_minus_EXECF_original": paired(execf, idx(main_df, "EXEC-F", "repairable")),
            "original_ALLF_minus_EXECF_same_cells": paired(idx(main_df, "ALL-F", "repairable").loc[allf.index.intersection(idx(main_df, "ALL-F", "repairable").index)],
                                                           idx(main_df, "EXEC-F", "repairable")),
            "ALL-F": descriptives("newline-rep", "ALL-F"), "EXEC-F": descriptives("newline-rep", "EXEC-F")}
    else:
        out["missing"].append("newline-rep")
    if have("newline-sat") and have("postgreen-A-sat"):
        df = load("newline-sat"); allf = idx(df, "ALL-F")
        out["D36"]["saturated"] = {"run": "newline-sat",
                                   "ALLF_fixed_minus_EXECF_postgreenA": paired(allf, idx(load("postgreen-A-sat"), "EXEC-F")),
                                   "ALLF_fixed_minus_ALLF_probe": paired(allf, idx(sat_df, "ALL-F")),
                                   "ALL-F": descriptives("newline-sat", "ALL-F")}
    elif not have("newline-sat"):
        out["missing"].append("newline-sat")

    # ---- D37
    for key, run, base, stratum in [("replication_silent_wrong", "aligned-ep-sw", ep_df, "silent_wrong"),
                                    ("main_signal_only", "aligned-so", main_df, "signal_only")]:
        if not have(run):
            out["missing"].append(run); continue
        df = load(run)
        eg, ef = idx(df, "EXEC-G"), idx(df, "EXEC-F")
        # arm order per cell, for the order-effect check
        order = {}
        for rec in RunStore(ROOT / "runs", run).read(strict=True):
            order[(rec["task_id"], rec["model"], rec["arm"])] = rec.get("arm_order_position")
        common = eg.index.intersection(ef.index)
        d = (eg.loc[common, "hidden_all_passed"] - ef.loc[common, "hidden_all_passed"]).values
        g_first = np.array([order.get((t, m, "EXEC-G")) == 0 for t, m in common])
        out["D37"][key] = {"run": run, "EXECG_aligned_minus_EXECF_sameday": paired(eg, ef),
                           "EXECG_aligned_minus_EXECG_original": paired(eg, idx(base, "EXEC-G", stratum)),
                           "EXECF_new_minus_EXECF_original": paired(ef, idx(base, "EXEC-F", stratum)),
                           "original_EXECG_minus_EXECF": paired(idx(base, "EXEC-G", stratum), idx(base, "EXEC-F", stratum)),
                           "order_effect": {"gated_first_cells": int(g_first.sum()),
                                            "d_when_gated_first": round(float(d[g_first].mean()), 4) if g_first.any() else None,
                                            "d_when_ungated_first": round(float(d[~g_first].mean()), 4) if (~g_first).any() else None},
                           "EXEC-G": descriptives(run, "EXEC-G"), "EXEC-F": descriptives(run, "EXEC-F")}
    dest = ROOT / "data" / "audit" / "reruns_d36_d37.json"
    dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))
    if out["missing"]:
        print(f"MISSING stores (partial): {out['missing']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
