#!/usr/bin/env python
"""Expected hidden-pass level after visible green, per policy and per arm (exploratory).

For a program whose visible tests pass at turn 0, the expected hidden-pass
rate of a continuing policy is q r + (1 - q) s (q share of silently wrong
programs, r repair rate on silent_wrong cells, s preservation rate on
saturated cells); stopping at green scores 1 - q. This script reports that
level, pooled at q = 353 / 2429 and per model at the model's own prescreen q,
for the post-green probe policies (D32 A, B, C; E1 A, B), the five main-run
arms (silent_wrong cells of the main run plus the same arm in the saturated
probe) and the corrected-harness ALL-F (newline-sw plus newline-sat). Intervals
are percentile bootstraps over tasks drawn independently within each cell set
(N_BOOT draws), as in scripts/analyse_mixture.py. The silent_wrong and
saturated rates of an arm come from different runs on different days (main run
Aug 19-20, saturated probe Aug 21; probes Sep 10 and Oct 2; corrected harness
Sep 11), and the saturated side rests on 118 cells from 47 tasks (43 / 39 / 36
per model), so each level is a composite of two samples rather than one
observed rate. Exploratory, post hoc, not pre-registered. Output:
data/audit/pooled_visible_green.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
from analyse_mixture import N_BOOT, Q_STUDY, SEED, SOURCES, draws  # noqa: E402
from analyse_mixture_models import MODEL_NAMES, NOTE, by_task, prescreen_q  # noqa: E402

ARMS = ["N", "EXEC-F", "EXEC-G", "ALL-F", "ALL-G"]
POLICIES = {}
for _source, _conds in SOURCES.items():
    for _cond, _pair in _conds.items():
        if _cond != "N_main":
            POLICIES[f"{_source}/{_cond}"] = _pair
for _arm in ARMS:
    POLICIES[f"main_arm/{_arm}"] = (("main", _arm), ("saturated-probe", _arm))
POLICIES["corrected_harness/ALL-F"] = (("newline-sw", "ALL-F"), ("newline-sat", "ALL-F"))

CAVEATS = [
    "silent_wrong rates and saturated rates of each policy or arm come from different runs on different days: "
    "main-run arms use main (Aug 19-20) for silent_wrong and saturated-probe (Aug 21) for saturated; "
    "D32 policies use postgreen-*-sw and postgreen-*-sat (Sep 10); E1 uses e1-sw and e1-sat (Oct 2); "
    "corrected ALL-F uses newline-sw and newline-sat (Sep 11)",
    "the saturated side rests on 118 cells from 47 tasks (per model 43 / 39 / 36), a seeded task-level sample "
    "of the saturated stratum, so the preservation rate s carries most of the interval width",
    "the two rates are combined with the prescreen mixing weight q, which is itself a point estimate; "
    "stop-at-green = 1 - q is reported without an interval",
]


def level_block(pair, q, rng, model=None):
    (run_sw, arm_sw), (run_sat, arm_sat) = pair
    if not (ROOT / "runs" / f"{run_sw}.jsonl").exists() or not (ROOT / "runs" / f"{run_sat}.jsonl").exists():
        return {"missing": [run_sw, run_sat]}
    g_sw, n_sw = by_task(run_sw, arm_sw, "silent_wrong", model)
    g_sat, n_sat = by_task(run_sat, arm_sat, "saturated", model)
    r = float(np.concatenate(list(g_sw.values())).mean()); s = float(np.concatenate(list(g_sat.values())).mean())
    rb, sb = draws(g_sw, rng), draws(g_sat, rng)
    level = q * r + (1 - q) * s; levelb = q * rb + (1 - q) * sb
    gain = level - (1 - q); gainb = levelb - (1 - q)
    return {
        "runs": {"silent_wrong": [run_sw, arm_sw, n_sw, len(g_sw)], "saturated": [run_sat, arm_sat, n_sat, len(g_sat)]},
        "repair_rate_r": round(r, 4), "preservation_rate_s": round(s, 4), "q_used": round(q, 4),
        "expected_level": round(level, 4),
        "expected_level_ci95": [round(float(np.percentile(levelb, 2.5)), 4), round(float(np.percentile(levelb, 97.5)), 4)],
        "level_minus_stop_at_green": round(gain, 4),
        "level_minus_stop_ci95": [round(float(np.percentile(gainb, 2.5)), 4), round(float(np.percentile(gainb, 97.5)), 4)],
    }


def main():
    rng = np.random.default_rng(SEED)
    per_model_q, pooled_q = prescreen_q()
    out = {"note": NOTE, "n_boot": N_BOOT, "seed": SEED, "method": __doc__.strip(), "caveats": CAVEATS,
           "model_names": MODEL_NAMES, "q_study": round(Q_STUDY, 4), "prescreen_q": {"per_model": per_model_q, "pooled": pooled_q},
           "pooled": {"q": round(Q_STUDY, 4), "stop_at_green": round(1 - Q_STUDY, 4), "policies": {}},
           "per_model": {}}
    for key, pair in POLICIES.items():
        out["pooled"]["policies"][key] = level_block(pair, Q_STUDY, rng)
    for model in sorted(MODEL_NAMES):
        q = per_model_q[model]["q"]
        mb = {"name": MODEL_NAMES[model], "q": q, "stop_at_green": round(1 - q, 4), "policies": {}}
        for key, pair in POLICIES.items():
            mb["policies"][key] = level_block(pair, q, rng, model)
        out["per_model"][model] = mb
    dest = ROOT / "data" / "audit" / "pooled_visible_green.json"
    dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")

    def show(label, blk):
        print(f"== {label}: stop-at-green {blk['stop_at_green']:.4f} (q {blk['q']})")
        for key, v in blk["policies"].items():
            if "missing" in v:
                print(f"  {key:28s} MISSING {v['missing']}"); continue
            print(f"  {key:28s} r {v['repair_rate_r']:.4f} s {v['preservation_rate_s']:.4f} "
                  f"level {v['expected_level']:.4f} {v['expected_level_ci95']} "
                  f"minus-stop {v['level_minus_stop_at_green']:+.4f} {v['level_minus_stop_ci95']}")
    show("pooled", out["pooled"])
    for model, mb in out["per_model"].items():
        show(f"{model} ({mb['name']})", mb)
    print(f"written: {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
