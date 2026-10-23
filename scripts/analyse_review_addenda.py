#!/usr/bin/env python
"""Numbers requested by the pre-submission review, computed from stored data.

  1. Per-arm feedback-turn token spend (RQ4 cost completeness).
  2. Baseline (turn-0) prevalence and paired cluster-bootstrap CIs for the
     headline code-quality deltas, so a change like -0.27 security findings
     is interpretable against how many findings exist at all.
  3. Uncertainty for the pooled visible-passing expectation that mixes the
     saturated-cell probe with the main run's silent_wrong marginals:
     cluster bootstrap over tasks within each component, weights fixed at
     the prescreen's 2,076:353.

Output: data/audit/review_addenda.json plus a printed summary.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyse import load  # noqa: E402
from repairloop.store.checkpoint import RunStore  # noqa: E402

RNG = np.random.default_rng(20260827)
W_SAT, W_SW = 2076 / 2429, 353 / 2429


def cluster_boot_mean(values, clusters, n=4000):
    """Bootstrap the mean by resampling task clusters with replacement."""
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    idx = {c: np.flatnonzero(clusters == c) for c in uniq}
    means = np.empty(n)
    for b in range(n):
        pick = RNG.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx[c] for c in pick])
        means[b] = values[sel].mean()
    return values.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def main() -> int:
    out: dict = {}

    # ---- 1. per-arm feedback-turn tokens (main run) -------------------
    tok = defaultdict(lambda: [0, 0])
    for rec in RunStore(ROOT / "runs", "main").read(strict=True):
        spend = sum(t.get("prompt_tokens", 0) + t.get("completion_tokens", 0)
                    for t in rec["turns"] if t["turn"] >= 1)
        a = tok[rec["arm"]]
        a[0] += spend
        a[1] += 1
    out["per_arm_feedback_tokens_main"] = {
        arm: {"mean": round(s / n), "n": n} for arm, (s, n) in sorted(tok.items())}
    print("per-arm mean feedback tokens (main):",
          {a: v["mean"] for a, v in out["per_arm_feedback_tokens_main"].items()})

    # ---- 2. quality baselines + CIs (repairable, main) ----------------
    # Per-trajectory turn-0 and deployed quality metrics.
    rows = []
    strata = {(r.task_id, r.model, r.arm): r.stratum
              for r in load("main").itertuples()}
    for rec in RunStore(ROOT / "runs", "main").read(strict=True):
        if strata.get((rec["task_id"], rec["model"], rec["arm"])) != "repairable":
            continue
        accepted = [t for t in rec["turns"] if t.get("accepted")]
        q0, qk = accepted[0].get("quality"), accepted[-1].get("quality")
        if not q0 or not qk:
            continue
        rows.append((rec["task_id"], rec["arm"], q0, qk))
    out["quality_repairable"] = {}
    for metric, key in (("style", "style_violations"),
                        ("security", "security_findings")):
        base_vals = [q0.get(key) for _t, _a, q0, _qk in rows
                     if q0.get(key) is not None]
        base = float(np.mean(base_vals))
        per_arm = {}
        for arm in ("N", "EXEC-F", "EXEC-G", "ALL-F", "ALL-G"):
            deltas, cl = [], []
            for t, a, q0, qk in rows:
                if a != arm or q0.get(key) is None or qk.get(key) is None:
                    continue
                deltas.append(qk[key] - q0[key])
                cl.append(t)
            m, lo, hi = cluster_boot_mean(deltas, cl)
            per_arm[arm] = {"delta": round(m, 2),
                            "ci95": [round(lo, 2), round(hi, 2)]}
        out["quality_repairable"][metric] = {"turn0_mean": round(base, 2),
                                             "delta_by_arm": per_arm}
        print(f"{metric}: turn-0 mean {base:.2f}; "
              + "  ".join(f"{a} {v['delta']:+.2f} [{v['ci95'][0]:+.2f},"
                          f"{v['ci95'][1]:+.2f}]" for a, v in per_arm.items()))

    # ---- 3. pooled visible-passing expectation with uncertainty -------
    def endpoints(run, stratum_want, arm):
        df = load(run)
        sub = df[(df.stratum == stratum_want) & (df.arm == arm)]
        return sub.hidden_all_passed.values, sub.task_id.values

    exp_out = {}
    for arm in ("N", "EXEC-F"):
        sat_v, sat_c = endpoints("saturated-probe", "saturated", arm)
        sw_v, sw_c = endpoints("main", "silent_wrong", arm)
        boots = np.empty(4000)
        for b in range(4000):
            def one(vals, cls):
                u = np.unique(cls)
                pick = RNG.choice(u, size=len(u), replace=True)
                sel = np.concatenate([np.flatnonzero(cls == c) for c in pick])
                return vals[sel].mean()
            boots[b] = W_SAT * one(sat_v, sat_c) + W_SW * one(sw_v, sw_c)
        est = W_SAT * sat_v.mean() + W_SW * sw_v.mean()
        exp_out[arm] = {"estimate": round(float(est), 3),
                        "ci95": [round(float(np.percentile(boots, 2.5)), 3),
                                 round(float(np.percentile(boots, 97.5)), 3)]}
        print(f"pooled visible-passing expectation {arm}: "
              f"{exp_out[arm]['estimate']} {exp_out[arm]['ci95']}")
    out["pooled_visible_passing_expectation"] = {
        "weights": {"saturated": round(W_SAT, 4), "silent_wrong": round(W_SW, 4)},
        **exp_out}

    dest = ROOT / "data" / "audit" / "review_addenda.json"
    dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("written:", dest.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
