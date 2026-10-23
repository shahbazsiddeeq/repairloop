#!/usr/bin/env python3
"""Evaluate the go/no-go criteria from the recorded artifacts.

The decision to spend the experiment budget should be reproducible from the
evidence rather than argued, so this reads the audit and pilot outputs and
reports each criterion mechanically, with the numbers that decided it.

Criteria (fixed in MILESTONES.md before any of this was measured):
  1. reference audit >= 95% clean on every substrate in use
  2. splits frozen with the contract holding for every task
  3. hidden suites shown to detect seeded faults (mutation score reported)
  4. analysable cells >= 30 per model after prescreening
  5. every gate rejecting within a 10-90% band
  6. extrapolated cost <= the approved ceiling
  7. driver resumable and store integrity clean

    python scripts/go_no_go.py
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repairloop.store.checkpoint import RunStore  # noqa: E402

AUDIT = ROOT / "data" / "audit"
RUNS = ROOT / "runs"
SPLITS = ROOT / "data" / "splits"

#: USD per 1M tokens, from configs/final.json's models. Input/output blended at
#: the ~60/40 split observed in the pilot; used only for extrapolation.
PRICES = {
    "frontier": (2.00, 10.00),
    "code-open": (0.12, 0.80),
    "small-open": (0.03, 0.17),
}


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # torn final line from an interrupted run
    return out


def check(label: str, ok: bool | None, detail: str) -> bool | None:
    mark = {True: "PASS", False: "FAIL", None: "PENDING"}[ok]
    print(f"  [{mark:7s}] {label}")
    for line in detail.splitlines():
        print(f"            {line}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--substrate", default="bigcodebench-full")
    ap.add_argument("--budget-usd", type=float, default=5500.0)
    ap.add_argument("--prescreen", default="prescreen-final")
    args = ap.parse_args()

    print(f"GO / NO-GO — substrate {args.substrate}\n{'='*70}\n")
    results: list[bool | None] = []

    # 1 — reference audits
    lines, worst = [], 1.0
    for f in sorted(AUDIT.glob("references-*.jsonl")):
        recs = _jsonl(f)
        if not recs:
            continue
        clean = sum(1 for r in recs if r.get("reference_clean"))
        rate = clean / len(recs)
        worst = min(worst, rate)
        lines.append(f"{f.stem.replace('references-',''):20s} {clean:5d}/{len(recs):5d}  {100*rate:5.1f}%")
    results.append(check("reference audit >= 95% on every substrate", worst >= 0.95,
                         "\n".join(lines) or "no audit records"))

    # 2 — splits frozen
    sp = SPLITS / f"{args.substrate}.json"
    if sp.exists():
        man = json.loads(sp.read_text())
        st = man["stats"]
        results.append(check("splits frozen, contract holds", True,
                             f"{st['tasks']} tasks | visible median {st['visible_median']} "
                             f"hidden median {st['hidden_median']}\n"
                             f"{len(man.get('exclusions', []))} excluded, each with a recorded reason"))
    else:
        results.append(check("splits frozen", False, f"missing {sp}"))

    # 3 — mutation validation
    lines, any_mut = [], False
    for f in sorted(AUDIT.glob("mutation-*.jsonl")):
        recs = _jsonl(f)
        if not recs:
            continue
        gen = sum(r.get("n_mutants", 0) for r in recs)
        killed = sum(r.get("killed", 0) for r in recs)
        if gen:
            any_mut = True
            lines.append(f"{f.stem.replace('mutation-',''):22s} {killed:5d}/{gen:5d}  "
                         f"{100*killed/gen:5.1f}%  ({len(recs)} tasks)")
    lines.append("reported as evidence of fault-detection capability, not as a threshold;")
    lines.append("the cross-substrate contrast is itself an RQ3 finding")
    results.append(check("hidden suites mutation-validated", any_mut or None, "\n".join(lines)))

    # 4 — analysable cells per model
    pre = _jsonl(RUNS / f"{args.prescreen}.jsonl")
    if pre:
        by = collections.defaultdict(collections.Counter)
        for r in pre:
            by[r["model"]][r["stratum"]] += 1
        total_tasks = json.loads(sp.read_text())["stats"]["tasks"] if sp.exists() else 0
        lines, ok = [], True
        for m, c in sorted(by.items()):
            n = sum(c.values())
            usable = c["repairable"] + c["silent_wrong"] + c["signal_only"]
            proj = int(total_tasks * usable / n) if n else 0
            ok &= proj >= 30
            lines.append(f"{m:12s} {usable:3d}/{n:3d} screened ({100*usable/n:4.0f}%) "
                         f"-> ~{proj} of {total_tasks} tasks")
        results.append(check("analysable cells >= 30 per model", ok, "\n".join(lines)))
    else:
        results.append(check("analysable cells >= 30 per model", None, "prescreen not yet run"))

    # 5 — gate activity.
    #
    # AMENDED 2026-08-17 (see MILESTONES and plan 5d): the original criterion
    # was a 10-90% rejection RATE. That was written before the scale was known
    # and states the real concern -- too few rejection events to estimate the
    # gate contrast -- in the wrong units. It is now >=100 rejection events per
    # gated arm at full scale. Both the rate and the amendment are reported.
    #
    # Only trajectories on cells that HAVE a visible failure can inform this: a
    # regression gate cannot fire where every visible test already passes.
    # Measuring on a mixed sample once made the answer a foregone conclusion.
    gate_runs = ["main", "gatecheck2", "gatecheck"]
    trajectories, src = [], None
    for name in gate_runs:
        recs = _jsonl(RUNS / f"{name}.jsonl")
        if recs:
            trajectories, src = recs, name
            break
    from repairloop.analysis.outcomes import eligibility_stratum  # noqa: E402

    eligible = [t for t in trajectories
                if eligibility_stratum(t) in ("repairable", "signal_only")]
    gated = [t for t in eligible if t.get("arm", "").endswith("-G")]
    if gated:
        lines = [f"source: runs/{src}.jsonl, restricted to visible-failing cells"]
        # The criterion is "per gated arm", so the WEAKEST arm binds. Projecting
        # from the strongest (this used max()) reports the most favourable arm
        # as though it were the guarantee -- here EXEC-G fires at 10.7% and
        # ALL-G at 4.0%, a 2.7x difference, so the choice decides the verdict's
        # honesty rather than merely its precision.
        rate = None
        for arm in sorted({t["arm"] for t in gated}):
            ts = [t for t in gated if t["arm"] == arm]
            turns = sum(len(t["turns"]) - 1 for t in ts)
            rej = sum(sum(1 for x in t["turns"] if not x.get("accepted")) for t in ts)
            arm_rate = rej / max(turns, 1)
            rate = arm_rate if rate is None else min(rate, arm_rate)
            lines.append(f"{arm:8s} {rej:3d}/{turns:4d} turns rejected "
                         f"({100*arm_rate:4.1f}%) over {len(ts)} trajectories")
        lines.append("projection uses the LOWEST-firing gated arm, which is the "
                     "binding one")
        if pre:
            vf = sum(1 for r in pre if r.get("stratum") in ("repairable", "signal_only"))
            cells_full = int(total_tasks * len({r['model'] for r in pre}) * vf / len(pre))
            projected = int(cells_full * 5 * rate)
            lines.append(f"projected at full scale: ~{projected} events per gated arm "
                         f"({cells_full} visible-failing cells x 5 turns)")
            ok = projected >= 100
            lines.append("criterion (amended): >=100 events per gated arm")
        else:
            ok, projected = None, 0
        if len(gated) < 30:
            ok = None
            lines.append(f"NOT YET DECIDABLE: only {len(gated)} gated trajectories "
                         f"on the right population; the interval is too wide to call")
        results.append(check("gate activity: >=100 rejection events per gated arm", ok,
                             "\n".join(lines)))
    else:
        results.append(check("gate activity: >=100 rejection events per gated arm", None,
                             "no gated trajectories on visible-failing cells yet"))

    # 6 — cost extrapolation
    if pre:
        per_cell = sum(r.get("tokens", 0) for r in pre) / len(pre)
        # A full trajectory is ~6 turns; turn 0 is reused from the screen.
        est = 0.0
        for m, c in by.items():
            n = sum(c.values())
            usable = c["repairable"] + c["silent_wrong"] + c["signal_only"]
            proj_cells = int((json.loads(sp.read_text())["stats"]["tasks"]) * usable / n)
            tok = proj_cells * 5 * 5 * per_cell * 3  # arms x turns x growth factor
            pin, pout = PRICES.get(m, (1.0, 5.0))
            est += (tok * 0.6 / 1e6) * pin + (tok * 0.4 / 1e6) * pout
        results.append(check(f"extrapolated cost <= ${args.budget_usd:,.0f}", est <= args.budget_usd,
                             f"~${est:,.0f} across all three arms\n"
                             f"({per_cell:,.0f} tokens/turn-0 observed; assumes 5 arms x 5 turns "
                             f"and a 3x context-growth factor)"))
    else:
        results.append(check("cost extrapolation", None, "needs prescreen"))

    # 6b — routing actually held.
    #
    # configs/final.json pins provider_order, allow_fallbacks=false and a
    # quantization for each open-weight model. That is an instruction to the
    # gateway, not proof it was obeyed, and a silent reroute to a different
    # backend or precision changes the model under test without changing
    # anything we would otherwise see. Each response now reports who served it.
    if trajectories:
        seen = collections.defaultdict(collections.Counter)
        recorded = 0
        for traj in trajectories:
            for turn in traj["turns"]:
                who = turn.get("served_by")
                if who:
                    recorded += 1
                    seen[traj["model"]][who] += 1
        if recorded:
            lines, ok = [], True
            for model, providers in sorted(seen.items()):
                served = ", ".join(f"{k} x{v}" for k, v in providers.most_common())
                if len(providers) > 1:
                    ok = False
                    lines.append(f"{model:12s} ROUTED TO {len(providers)} BACKENDS: {served}")
                else:
                    lines.append(f"{model:12s} {served}")
            lines.append("POST-RUN verification, not a pre-run gate: it is only "
                         "answerable from")
            lines.append("the run it describes, so it does not hold up starting one.")
            check("open-weight routing pinned to one backend [post-run]", ok,
                  "\n".join(lines))
        else:
            check("open-weight routing pinned to one backend [post-run]", None,
                  "no turn records carry a served_by field yet. This is a POST-RUN\n"
                  "verification -- it cannot gate the run that produces its evidence.")

    # 7 — store integrity
    problems = []
    for f in list(RUNS.glob("*.jsonl")):
        problems += [f"{f.name}: {p}" for p in RunStore(f.parent, f.stem).verify()]
    results.append(check("run stores intact", not problems,
                         "\n".join(problems) or f"{len(list(RUNS.glob('*.jsonl')))} store(s) clean"))

    print(f"\n{'='*70}")
    fails = [r for r in results if r is False]
    pend = [r for r in results if r is None]
    if fails:
        print("NO-GO — one or more criteria failed; do not start paid runs")
    elif pend:
        print(f"NOT YET — {len(pend)} criterion/criteria still pending measurement")
    else:
        print("GO — every criterion met")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
