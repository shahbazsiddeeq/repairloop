#!/usr/bin/env python3
"""Compare the same model's cells served through two different vendors.

The frontier arm was originally called on the Anthropic API directly. That
account hit its spend cap 35% of the way through, so the arm was re-pointed at
the same weights via OpenRouter and re-run from scratch. The direct-served cells
were kept rather than discarded, which turns an accident into evidence: identical
weights, identical prompts, identical grading, two serving stacks.

That is worth reporting either way. If the paths agree, a reviewer asking
"does your vendor route affect your results?" gets a measurement instead of a
reassurance. If they disagree, that is a finding about the reproducibility of
hosted-model research generally, and it would apply to every paper that reaches
a model through a gateway without checking.

Only cells present in BOTH runs are compared, paired by (task, arm), so this is
a within-cell comparison and task difficulty cancels.

    python scripts/compare_serving_paths.py \\
        --a main --b main-frontier-anthropic-direct --model frontier
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repairloop.analysis.outcomes import outcome  # noqa: E402
from repairloop.store.checkpoint import RunStore  # noqa: E402


def load(run: str, model: str) -> dict[tuple[str, str], dict]:
    out = {}
    for rec in RunStore(ROOT / "runs", run).read(strict=True):
        if rec["model"] != model:
            continue
        o = outcome(rec)
        served = {t.get("served_by", "") for t in rec["turns"] if t.get("served_by")}
        out[(rec["task_id"], rec["arm"])] = {
            "hidden_all_passed": int(o.hidden_all_passed),
            "hidden_rate": o.hidden_passed / max(o.hidden_total, 1),
            "turn0_sha": rec.get("turn0_sha", ""),
            "tokens": o.total_tokens,
            "served_by": sorted(served),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", required=True, help="run id served one way")
    ap.add_argument("--b", required=True, help="run id served the other way")
    ap.add_argument("--model", default="frontier")
    args = ap.parse_args()

    a, b = load(args.a, args.model), load(args.b, args.model)
    shared = sorted(set(a) & set(b))
    print(f"SERVING-PATH COMPARISON — model {args.model!r}")
    print("=" * 72)
    print(f"  {args.a}: {len(a)} cells   {args.b}: {len(b)} cells   "
          f"overlapping: {len(shared)}")
    if not shared:
        print("\n  No overlapping cells yet. The re-run has not reached the tasks")
        print("  the earlier path covered; re-run this once it has.")
        return 1

    prov = collections.Counter()
    for key in shared:
        prov[(tuple(a[key]['served_by']), tuple(b[key]['served_by']))] += 1
    for (pa, pb), n in prov.most_common():
        print(f"  served_by {pa or ('(unreported)',)} vs {pb or ('(unreported)',)}: {n} cells")

    # Turn 0 is NOT evidence here and must not be presented as such. Both runs
    # take it from the same prescreen cache (run_experiment passes the screened
    # turn0_program straight through), so identical turn-0 programs are
    # guaranteed by construction and say nothing about either vendor. The first
    # version of this script reported 100% agreement as though it were a
    # finding. Turns 1..K are generated fresh in each run and are the only part
    # that carries information.
    same_turn0 = sum(1 for k in shared if a[k]["turn0_sha"] and
                     a[k]["turn0_sha"] == b[k]["turn0_sha"])
    print(f"\n  identical turn-0 program: {same_turn0}/{len(shared)} "
          f"-- EXPECTED, not evidence:")
    print("  both runs reuse the same cached turn-0 from the prescreen, so this")
    print("  is true by construction. Only turns 1..K are generated per run.")

    agree = sum(1 for k in shared if a[k]["hidden_all_passed"] == b[k]["hidden_all_passed"])
    da = statistics.fmean(a[k]["hidden_all_passed"] for k in shared)
    db = statistics.fmean(b[k]["hidden_all_passed"] for k in shared)
    rate_diff = [a[k]["hidden_rate"] - b[k]["hidden_rate"] for k in shared]
    print(f"\n  endpoint agreement:  {agree}/{len(shared)} ({agree/len(shared):.0%})")
    print(f"  hidden_all_passed:   {args.a} {da:.3f}  vs  {args.b} {db:.3f}  "
          f"(delta {da-db:+.3f})")
    print(f"  hidden_rate delta:   mean {statistics.fmean(rate_diff):+.4f}, "
          f"mean|delta| {statistics.fmean(abs(x) for x in rate_diff):.4f}")

    ta = statistics.fmean(a[k]["tokens"] for k in shared)
    tb = statistics.fmean(b[k]["tokens"] for k in shared)
    print(f"  tokens/trajectory:   {ta:,.0f} vs {tb:,.0f}")

    out = ROOT / "data" / "audit" / f"serving_path_{args.model}.json"
    out.write_text(json.dumps({
        "model": args.model, "run_a": args.a, "run_b": args.b,
        "n_overlapping_cells": len(shared),
        "endpoint_agreement": agree / len(shared),
        "mean_a": da, "mean_b": db,
        "identical_turn0_fraction": same_turn0 / len(shared),
        "turn0_caveat": "Turn 0 is reused from the prescreen cache by both runs, "
                        "so identical turn-0 programs are guaranteed by "
                        "construction and are NOT evidence about the serving path.",
        "note": "Within-cell paired comparison over turns 1..K. The model sets no "
                "temperature or seed, so disagreement mixes sampling noise with "
                "any serving-path effect and the two cannot be separated without "
                "a same-vendor repeat. Report the agreement rate with that caveat, "
                "not as a clean serving-path estimate.",
    }, indent=2))
    print(f"\n  written: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
