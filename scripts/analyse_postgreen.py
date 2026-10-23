#!/usr/bin/env python
"""Analyse the post-green wording probe (decision D32) against the main run.

The feedback arms' passing-state prompt in the main run bundled a factual
report ("All visible tests pass.") with a licence to stop ("finalise it; make a
change only if you are confident"). The control-wording probe showed that a
licence alone collapses editing, so the main data cannot say whether the report
or the licence stalls the loop. This probe reruns EXEC-F under three tails on
the same silent_wrong and saturated cells, branching from the shared prescreen
turn 0, so every new trajectory pairs cell by cell with an existing one:

  A  (v1)  the original tail, rerun contemporaneously
  B' (v2)  the control arm's own revision-pressing sentence
  C  (v3)  a continued-review sentence that permits an unchanged return

Pre-registered family (Holm, m=4): B'-A and C-A in each stratum; primary is
B'-A in silent_wrong. Nominal cross-run comparisons: B'-N(v1), B'-N(v3),
A(new)-A(main). Inference matches analyse.py. Output:
data/audit/probe_post_green.json. Missing stores are named, never silently
skipped, so a partial invocation cannot present itself as the full probe.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from analyse import cluster_bootstrap_ci, holm, load, sign_flip_p  # noqa: E402
from repairloop.store.checkpoint import RunStore  # noqa: E402

CONDITIONS = {"A": "v1", "B": "v2", "C": "v3"}
STRATA = {"sw": ("silent_wrong", "main", "main"),          # baseline run for N and EXEC-F
          "sat": ("saturated", "saturated-probe", "saturated-probe")}


def store_name(cond: str, stratum: str) -> str:
    return f"postgreen-{cond}-{stratum}"


def paired(a, b) -> dict:
    common = a.index.intersection(b.index)
    d = (a.loc[common, "hidden_all_passed"]
         - b.loc[common, "hidden_all_passed"]).values.astype(float)
    tasks = np.array([t for t, _ in common])
    if len(d) == 0:
        return {"n_pairs": 0}
    lo, hi = cluster_bootstrap_ci(d, tasks)
    return {
        "n_pairs": int(len(d)),
        "n_tasks": int(len(np.unique(tasks))),
        "mean_a": round(float(a.loc[common, "hidden_all_passed"].mean()), 4),
        "mean_b": round(float(b.loc[common, "hidden_all_passed"].mean()), 4),
        "d": round(float(d.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p": round(float(sign_flip_p(d, tasks)), 5),
        "k_discordant": int((d != 0).sum()),
    }


def descriptives(run_id: str, arm: str) -> dict:
    """Editing behaviour per trajectory, from the raw records."""
    distinct, identical_turns, total_turns, last_edit, hid_regress, hid_improve, tokens = [], 0, 0, [], 0, 0, []
    unchanged = 0
    n = 0
    for rec in RunStore(ROOT / "runs", run_id).read(strict=True):
        if rec["arm"] != arm:
            continue
        n += 1
        turns = rec["turns"]
        shas = [t["program_sha"] for t in turns]
        distinct.append(len(set(shas)))
        for prev, cur in zip(turns, turns[1:]):
            total_turns += 1
            identical_turns += int(cur["program_sha"] == prev["active_program_sha"])
        accepted = [t for t in turns if t["accepted"]]
        deployed = accepted[-1]
        changes = [t["turn"] for t in accepted[1:] if t["program_sha"] != turns[0]["program_sha"]]
        last_edit.append(max(changes) if changes else 0)
        unchanged += int(deployed["program_sha"] == turns[0]["program_sha"])
        h0, h1 = turns[0]["hidden"]["n_passed"], deployed["hidden"]["n_passed"]
        hid_regress += int(h1 < h0)
        hid_improve += int(h1 > h0)
        tokens.append(rec["total_tokens"])
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "distinct_programs_mean": round(statistics.mean(distinct), 3),
        "distinct_programs_median": statistics.median(distinct),
        "share_at_most_2_distinct": round(sum(d <= 2 for d in distinct) / n, 3),
        "identical_program_turn_share": round(identical_turns / max(total_turns, 1), 3),
        "deployed_unchanged_from_turn0": round(unchanged / n, 3),
        "hidden_regressed_share": round(hid_regress / n, 3),
        "hidden_improved_share": round(hid_improve / n, 3),
        "last_edit_turn_mean": round(statistics.mean(last_edit), 2),
        "tokens_mean": round(statistics.mean(tokens)),
    }


def main() -> int:
    out: dict = {"decision": "D32", "conditions": CONDITIONS, "strata": {}, "missing": [],
                 "family": [], "nominal": {}}
    family_p, family_keys = [], []
    for short, (stratum, base_run, _) in STRATA.items():
        base = load(base_run)
        base = base[base.stratum == stratum] if short == "sw" else base
        base_n = base[base.arm == "N"].set_index(["task_id", "model"])
        base_ef = base[base.arm == "EXEC-F"].set_index(["task_id", "model"])
        conds = {}
        for cond in CONDITIONS:
            rid = store_name(cond, short)
            if not (ROOT / "runs" / f"{rid}.jsonl").exists():
                out["missing"].append(rid)
                continue
            df = load(rid)
            conds[cond] = df[df.arm == "EXEC-F"].set_index(["task_id", "model"])
            out["strata"].setdefault(stratum, {})[cond] = {
                "run": rid, "n": int(len(conds[cond])),
                "mean": round(float(conds[cond]["hidden_all_passed"].mean()), 4),
                "descriptives": descriptives(rid, "EXEC-F"),
            }
        s = out["strata"].setdefault(stratum, {})
        if "A" in conds:
            s["A_new_minus_A_main"] = paired(conds["A"], base_ef)
        for cond in ("B", "C"):
            if cond in conds and "A" in conds:
                r = paired(conds[cond], conds["A"])
                s[f"{cond}_minus_A"] = r
                family_keys.append(f"{stratum}:{cond}_minus_A"); family_p.append(r["p"])
            if cond in conds:
                s[f"{cond}_minus_N_v1"] = paired(conds[cond], base_n)
                s[f"{cond}_minus_EXEC_F_main"] = paired(conds[cond], base_ef)
        if short == "sw" and "B" in conds and (ROOT / "runs" / "control-v3.jsonl").exists():
            v3 = load("control-v3"); v3 = v3[v3.arm == "N"].set_index(["task_id", "model"])
            s["B_minus_N_v3"] = paired(conds["B"], v3)
        s["N_baseline"] = {"run": base_run, "n": int(len(base_n)),
                           "mean": round(float(base_n["hidden_all_passed"].mean()), 4),
                           "descriptives": descriptives(base_run, "N") if short == "sat" else None}
        s["EXEC_F_main"] = {"run": base_run, "n": int(len(base_ef)),
                            "mean": round(float(base_ef["hidden_all_passed"].mean()), 4)}
    if family_p:
        adj = holm(family_p)
        out["family"] = [{"contrast": k, "p": p, "holm_p": round(a, 5)}
                         for k, p, a in zip(family_keys, family_p, adj)]
    dest = ROOT / "data" / "audit" / "probe_post_green.json"
    dest.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))
    print(f"\nwritten: {dest.relative_to(ROOT)}")
    if out["missing"]:
        print(f"MISSING stores (analysis is partial): {out['missing']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
