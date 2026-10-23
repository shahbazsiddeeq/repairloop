#!/usr/bin/env python
"""Mixture sensitivity of the stop-at-green decision (Section IV-H).

Let q be the share of silently wrong programs among programs whose visible
tests pass at turn 0, r the hidden-all-pass rate a continuing policy reaches
on silent_wrong cells (repair) and s the rate it keeps on saturated cells
(preservation). Expected hidden-pass rate of continuing is q r + (1 - q) s;
stopping at green scores 1 - q. Continuing beats stopping above
q* = (1 - s) / (r + 1 - s). The two rates come from disjoint cell sets, so the
interval is a percentile bootstrap over tasks drawn independently within each
set (N_BOOT draws, threshold recomputed per draw; a draw with s = 1 gives
q* = 0, with r = 0 and s < 1 gives q* = 1, neither is dropped). Rates are
taken from the sequential post-green probe (D32, conditions A, B, C; all 353
silent_wrong and 118 saturated cells of each store) and, as a sensitivity
check, from the randomized interleaved rerun (D40, A and B). The main run's N
arm is included for reference (silent_wrong by stratum label, saturated probe).
Also reports continuing minus stopping at the prescreen's q. Output:
data/audit/mixture_sensitivity.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
from analyse import load  # noqa: E402

N_BOOT = 10_000
SEED = 20260817
Q_STUDY = 353 / 2429  # silent_wrong cells among visible-passing cells in the prescreen (FACTS)

SOURCES = {
    "sequential_probe_D32": {
        "A": (("postgreen-A-sw", "EXEC-F"), ("postgreen-A-sat", "EXEC-F")),
        "B": (("postgreen-B-sw", "EXEC-F"), ("postgreen-B-sat", "EXEC-F")),
        "C": (("postgreen-C-sw", "EXEC-F"), ("postgreen-C-sat", "EXEC-F")),
        "N_main": (("main", "N"), ("saturated-probe", "N")),
    },
    "randomized_rerun_E1": {
        "A": (("e1-sw", "EXEC-F@v1"), ("e1-sat", "EXEC-F@v1")),
        "B": (("e1-sw", "EXEC-F@v2"), ("e1-sat", "EXEC-F@v2")),
    },
}


def by_task(run, arm, stratum):
    # The probe and rerun stores are the cell populations themselves (every
    # cell of the main run's stratum, or of the saturated probe), so they are
    # used whole, as in the paper's probe rates; the per-trajectory stratum
    # label is applied only when a store holds several strata (the main run).
    df = load(run)
    df = df[df.arm == arm]
    if run == "main":
        df = df[df.stratum == stratum]
    groups = {t: g["hidden_all_passed"].to_numpy(dtype=float) for t, g in df.groupby("task_id")}
    return groups, int(len(df))


def draws(groups, rng):
    tasks = list(groups)
    out = np.empty(N_BOOT)
    for i in range(N_BOOT):
        pick = rng.integers(0, len(tasks), len(tasks))
        out[i] = np.concatenate([groups[tasks[j]] for j in pick]).mean()
    return out


def threshold(r, s):
    den = r + 1.0 - s
    return np.where(den > 0, (1.0 - s) / np.where(den > 0, den, 1.0), 1.0)


def main():
    rng = np.random.default_rng(SEED)
    out = {"n_boot": N_BOOT, "seed": SEED, "q_study": round(Q_STUDY, 4), "method": __doc__.strip(), "sources": {}}
    for source, conds in SOURCES.items():
        block = {}
        for cond, ((run_sw, arm_sw), (run_sat, arm_sat)) in conds.items():
            if not (ROOT / "runs" / f"{run_sw}.jsonl").exists() or not (ROOT / "runs" / f"{run_sat}.jsonl").exists():
                block[cond] = {"missing": [run_sw, run_sat]}; continue
            g_sw, n_sw = by_task(run_sw, arm_sw, "silent_wrong")
            g_sat, n_sat = by_task(run_sat, arm_sat, "saturated")
            r = float(np.concatenate(list(g_sw.values())).mean()); s = float(np.concatenate(list(g_sat.values())).mean())
            rb, sb = draws(g_sw, rng), draws(g_sat, rng)
            q = threshold(np.array([r]), np.array([s]))[0]; qb = threshold(rb, sb)
            gain = Q_STUDY * r + (1 - Q_STUDY) * s - (1 - Q_STUDY)
            gainb = Q_STUDY * rb + (1 - Q_STUDY) * sb - (1 - Q_STUDY)
            block[cond] = {
                "runs": {"silent_wrong": [run_sw, arm_sw, n_sw, len(g_sw)], "saturated": [run_sat, arm_sat, n_sat, len(g_sat)]},
                "repair_rate_r": round(r, 4), "preservation_rate_s": round(s, 4),
                "q_star": round(float(q), 3), "q_star_ci95": [round(float(np.percentile(qb, 2.5)), 3), round(float(np.percentile(qb, 97.5)), 3)],
                "degenerate_draws": {"s_eq_1": int((sb == 1).sum()), "r_eq_0": int((rb == 0).sum())},
                "continue_minus_stop_at_q_study": round(float(gain), 4),
                "continue_minus_stop_ci95": [round(float(np.percentile(gainb, 2.5)), 4), round(float(np.percentile(gainb, 97.5)), 4)],
            }
        out["sources"][source] = block
    dest = ROOT / "data" / "audit" / "mixture_sensitivity.json"
    dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    for source, block in out["sources"].items():
        for cond, v in block.items():
            if "missing" in v:
                print(source, cond, "MISSING", v["missing"]); continue
            print(f"{source:24s} {cond:7s} r {v['repair_rate_r']:.4f} s {v['preservation_rate_s']:.4f} "
                  f"q* {v['q_star']:.3f} {v['q_star_ci95']} cont-stop@q {v['continue_minus_stop_at_q_study']:+.4f} {v['continue_minus_stop_ci95']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
