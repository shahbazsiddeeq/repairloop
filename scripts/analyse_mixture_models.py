#!/usr/bin/env python
"""Per-model mixture sensitivity of the stop-at-green decision (exploratory).

Same estimator as scripts/analyse_mixture.py, applied within each model:
repair rate r on the silent_wrong cells, preservation rate s on the saturated
cells, break-even q* = (1 - s) / (r + 1 - s), continuing minus stopping at the
model's own prescreen q (silent_wrong cells over visible-passing cells of that
model in prescreen-final). Intervals are percentile bootstraps over tasks drawn
independently within each cell set (N_BOOT draws, threshold recomputed per
draw). Where the point estimate has s = 1, q* is 0 by construction and the
lower bound is not informative; such blocks are flagged and a one-sided 95%
upper bound is reported beside the two-sided interval. Per-model cell counts
are small on the saturated side (43 / 39 / 36 cells), so the intervals are
wide. Exploratory, post hoc, not pre-registered. Output:
data/audit/mixture_sensitivity_by_model.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
from analyse import load  # noqa: E402
from analyse_mixture import N_BOOT, Q_STUDY, SEED, SOURCES, draws, threshold  # noqa: E402

MODEL_NAMES = {"frontier": "Sonnet-5", "code-open": "Qwen3-Coder", "small-open": "GPT-OSS"}
NOTE = "exploratory, post hoc, not pre-registered"

_CACHE: dict[str, object] = {}


def frame(run):
    if run not in _CACHE:
        _CACHE[run] = load(run)
    return _CACHE[run]


def by_task(run, arm, stratum, model=None):
    """Per-task arrays of hidden_all_passed; mirrors analyse_mixture.by_task with a model filter."""
    df = frame(run)
    df = df[df.arm == arm]
    if run == "main":
        df = df[df.stratum == stratum]
    if model is not None:
        df = df[df.model == model]
    groups = {t: g["hidden_all_passed"].to_numpy(dtype=float) for t, g in df.groupby("task_id")}
    return groups, int(len(df))


def prescreen_q():
    """Silent_wrong cells over visible-passing cells in prescreen-final, per model and pooled."""
    cells = json.loads((ROOT / "data" / "audit" / "prescreen-final_strata.json").read_text())["cells"]
    out = {}
    for c in cells:
        if not c["visible"]["all_passed"]:
            continue
        d = out.setdefault(c["model"], {"silent_wrong": 0, "visible_passing": 0})
        d["visible_passing"] += 1
        d["silent_wrong"] += int(c["stratum"] == "silent_wrong")
    pooled = {"silent_wrong": sum(v["silent_wrong"] for v in out.values()),
              "visible_passing": sum(v["visible_passing"] for v in out.values())}
    for d in list(out.values()) + [pooled]:
        d["q"] = round(d["silent_wrong"] / d["visible_passing"], 4)
    assert abs(pooled["q"] - round(Q_STUDY, 4)) < 1e-4, (pooled, Q_STUDY)
    return out, pooled


def block(run_sw, arm_sw, run_sat, arm_sat, q, rng, model=None):
    g_sw, n_sw = by_task(run_sw, arm_sw, "silent_wrong", model)
    g_sat, n_sat = by_task(run_sat, arm_sat, "saturated", model)
    r = float(np.concatenate(list(g_sw.values())).mean()); s = float(np.concatenate(list(g_sat.values())).mean())
    rb, sb = draws(g_sw, rng), draws(g_sat, rng)
    qstar = float(threshold(np.array([r]), np.array([s]))[0]); qb = threshold(rb, sb)
    gain = q * r + (1 - q) * s - (1 - q); gainb = q * rb + (1 - q) * sb - (1 - q)
    level = q * r + (1 - q) * s; levelb = q * rb + (1 - q) * sb
    degenerate = s >= 1.0
    out = {
        "runs": {"silent_wrong": [run_sw, arm_sw, n_sw, len(g_sw)], "saturated": [run_sat, arm_sat, n_sat, len(g_sat)]},
        "repair_rate_r": round(r, 4), "preservation_rate_s": round(s, 4),
        "q_star": round(qstar, 3),
        "q_star_ci95": [round(float(np.percentile(qb, 2.5)), 3), round(float(np.percentile(qb, 97.5)), 3)],
        "q_star_one_sided_upper95": round(float(np.percentile(qb, 95)), 3),
        "q_star_degenerate": bool(degenerate),
        "degenerate_draws": {"s_eq_1": int((sb == 1).sum()), "r_eq_0": int((rb == 0).sum())},
        "q_used": round(q, 4),
        "expected_level_at_q": round(level, 4),
        "expected_level_ci95": [round(float(np.percentile(levelb, 2.5)), 4), round(float(np.percentile(levelb, 97.5)), 4)],
        "continue_minus_stop_at_q": round(float(gain), 4),
        "continue_minus_stop_ci95": [round(float(np.percentile(gainb, 2.5)), 4), round(float(np.percentile(gainb, 97.5)), 4)],
    }
    if degenerate:
        # Every resample of an all-ones cell set is all ones, so the bootstrap
        # cannot move s off 1 and the percentile bounds collapse to 0. The
        # informative one-sided bound comes from the exact binomial upper
        # limit on the loss rate 1 - s given 0 losses in n_sat cells
        # (1 - 0.05^(1/n), the rule of three), with r at its point estimate.
        loss_upper = 1.0 - 0.05 ** (1.0 / n_sat)
        out["q_star_one_sided_upper95"] = round(float(loss_upper / (r + loss_upper)), 3)
        out["q_star_note"] = ("s = 1 in the point estimate (no saturated cell lost in %d cells), so q* = 0 by "
                              "construction and the task bootstrap cannot move it; the two-sided interval is "
                              "uninformative. q_star_one_sided_upper95 is the exact binomial 95%% upper bound on the "
                              "loss rate 1 - s (%.3f) combined with the point estimate of r, a one-sided bound only"
                              % (n_sat, loss_upper))
    return out


def main():
    rng = np.random.default_rng(SEED)
    per_model_q, pooled_q = prescreen_q()
    out = {"note": NOTE, "n_boot": N_BOOT, "seed": SEED, "method": __doc__.strip(),
           "model_names": MODEL_NAMES, "prescreen_q": {"per_model": per_model_q, "pooled": pooled_q},
           "q_star_interval_note": ("two-sided 95% percentile interval over task-clustered draws; where "
                                    "q_star_degenerate is true only the one-sided upper bound is informative"),
           "models": {}}
    for model in sorted(MODEL_NAMES):
        q = per_model_q[model]["q"]
        mblock = {"name": MODEL_NAMES[model], "q_model": q, "sources": {}}
        for source, conds in SOURCES.items():
            sblock = {}
            for cond, ((run_sw, arm_sw), (run_sat, arm_sat)) in conds.items():
                if not (ROOT / "runs" / f"{run_sw}.jsonl").exists() or not (ROOT / "runs" / f"{run_sat}.jsonl").exists():
                    sblock[cond] = {"missing": [run_sw, run_sat]}; continue
                sblock[cond] = block(run_sw, arm_sw, run_sat, arm_sat, q, rng, model)
            mblock["sources"][source] = sblock
        out["models"][model] = mblock
    dest = ROOT / "data" / "audit" / "mixture_sensitivity_by_model.json"
    dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    for model, mb in out["models"].items():
        print(f"== {model} ({mb['name']}) q_model {mb['q_model']}")
        for source, sb in mb["sources"].items():
            for cond, v in sb.items():
                if "missing" in v:
                    print(source, cond, "MISSING", v["missing"]); continue
                flag = " (degenerate: s=1, one-sided upper %.3f)" % v["q_star_one_sided_upper95"] if v["q_star_degenerate"] else ""
                print(f"  {source:24s} {cond:7s} r {v['repair_rate_r']:.4f} s {v['preservation_rate_s']:.4f} "
                      f"q* {v['q_star']:.3f} {v['q_star_ci95']}{flag} "
                      f"cont-stop@q {v['continue_minus_stop_at_q']:+.4f} {v['continue_minus_stop_ci95']}")
    print(f"written: {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
