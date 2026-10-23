#!/usr/bin/env python
"""Analyse the control-wording probe against the main run.

The silent_wrong reversal is a claim about a no-signal loop, but the main
experiment instantiates "no signal" as one sentence. This script asks whether
the finding survives rewording, by pairing each probe run's N arm with the
main run's N and EXEC-F arms on the same silent_wrong cells. Pairing is valid
because every run branches from the same cached prescreen turn-0 program.

Two comparisons per wording:
  N(vX) - N(v1)     does the wording itself move the endpoint?
  N(vX) - EXEC-F    does the reversal still hold under this wording?

Inference matches analyse.py: cluster sign-flip permutation p (clustered by
task), paired cluster-bootstrap 95% CI. Results go to
data/audit/probe_control_wording.json so every number in the paper traces to
an audit artifact. Runs that do not exist yet are skipped and named, so a
partial invocation cannot silently present itself as the full probe.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from analyse import cluster_bootstrap_ci, load, sign_flip_p  # noqa: E402

PROBE_RUNS = {"v2": "control-v2", "v3": "control-v3"}


def paired(a, b) -> dict:
    common = a.index.intersection(b.index)
    d = (a.loc[common, "hidden_all_passed"]
         - b.loc[common, "hidden_all_passed"]).values.astype(float)
    tasks = np.array([t for t, _ in common])
    lo, hi = cluster_bootstrap_ci(d, tasks)
    return {
        "n_pairs": int(len(d)),
        "mean_a": round(float(a.loc[common, "hidden_all_passed"].mean()), 4),
        "mean_b": round(float(b.loc[common, "hidden_all_passed"].mean()), 4),
        "d": round(float(d.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p": round(float(sign_flip_p(d, tasks)), 4),
        "k_discordant": int((d != 0).sum()),
    }


def main() -> int:
    main_df = load("main")
    sw = main_df[main_df.stratum == "silent_wrong"]
    main_n = sw[sw.arm == "N"].set_index(["task_id", "model"])
    main_ef = sw[sw.arm == "EXEC-F"].set_index(["task_id", "model"])

    out: dict = {"stratum": "silent_wrong", "substrate": "bigcodebench-full",
                 "baseline_run": "main", "wordings": {}, "missing": []}
    for wording, run_id in PROBE_RUNS.items():
        if not (ROOT / "runs" / f"{run_id}.jsonl").exists():
            out["missing"].append(run_id)
            continue
        probe = load(run_id)
        probe_n = probe[probe.arm == "N"].set_index(["task_id", "model"])
        out["wordings"][wording] = {
            "run": run_id,
            "vs_main_N": paired(probe_n, main_n),
            "vs_main_EXEC_F": paired(probe_n, main_ef),
        }
        w = out["wordings"][wording]
        print(f"--- wording {wording} ({run_id}) ---")
        for label, r in (("N(vX) - N(v1)  ", w["vs_main_N"]),
                         ("N(vX) - EXEC-F ", w["vs_main_EXEC_F"])):
            print(f"  {label} n={r['n_pairs']} mean_probe={r['mean_a']:.3f} "
                  f"mean_base={r['mean_b']:.3f} d={r['d']:+.3f} "
                  f"[{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}] "
                  f"p={r['p']:.4f} k={r['k_discordant']}")
    if out["missing"]:
        print(f"\n  missing run(s), not analysed: {out['missing']}")

    dest = ROOT / "data" / "audit" / "probe_control_wording.json"
    dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"\nwritten: {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
