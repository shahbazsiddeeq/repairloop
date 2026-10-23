#!/usr/bin/env python3
"""Calibrate the overfitting measure against its own null distribution.

The paper's most attackable claim is that a visible-minus-hidden pass-rate gap
measures OVERFITTING rather than the two suites simply being unequal
instruments. The honest answer is not an argument, it is a null: split the
HIDDEN suite into two halves, H-A and H-B. Neither was ever shown to the model,
so no repair could have overfitted to either. Any gap between them is what this
measure reports when overfitting is definitionally absent.

That gives two numbers to compare:

    delta_gap(visible, hidden)   -- the reported effect
    delta_gap(H-A, H-B)          -- the same statistic where the effect cannot exist

If they are the same size, the measure is reporting suite noise and the finding
does not survive. If the first is materially larger, the measure is picking up
something the null cannot produce, and the paper can say so with a number
instead of a paragraph.

This is a true placebo rather than a robustness check, and it costs nothing at
the API: every candidate program is already stored in the run log, so the halves
are re-graded offline. It CANNOT be done by splitting the visible side, because
the model was shown all of it -- a "never shown" half has to come from the
hidden side.

    python scripts/audit_gap_null.py --run main

Grading is the slow part; use --limit while iterating.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repairloop.store.checkpoint import RunStore  # noqa: E402
from repairloop.substrates.bigcodebench import BigCodeBenchFull, BigCodeBenchHard  # noqa: E402
from repairloop.substrates.evalplus import HumanEvalPlus, MbppPlus  # noqa: E402

UP = ROOT / "data" / "upstream"
SUBSTRATES = {
    "bigcodebench-full": lambda: BigCodeBenchFull(UP / "bigcodebench-full-v0.1.4.parquet"),
    "bigcodebench-hard": lambda: BigCodeBenchHard(UP / "bigcodebench-hard-v0.1.4.parquet"),
    "humanevalplus": lambda: HumanEvalPlus(UP / "HumanEvalPlus-v0.1.10.jsonl.gz"),
    "mbppplus": lambda: MbppPlus(UP / "MbppPlus-v0.2.0.jsonl.gz"),
}


def halve(task) -> tuple[tuple, tuple]:
    """Split the hidden units in two, by the same rule that made the split.

    Hashing the uid rather than taking a positional slice, for the reason the
    original split does it: upstream suites tend to put simple cases first, so a
    positional halving would make H-A systematically easier and manufacture
    exactly the offset this script exists to measure.
    """
    keyed = sorted(
        task.hidden_tests,
        key=lambda u: hashlib.sha256(f"null::{task.task_id}::{u.uid}".encode()).hexdigest(),
    )
    cut = len(keyed) // 2
    return tuple(keyed[:cut]), tuple(keyed[cut:])


def rate(result) -> float:
    total = len(result.passed) + len(result.failed)
    return len(result.passed) / total if total else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="main")
    ap.add_argument("--limit", type=int, default=None, help="trajectories to grade")
    ap.add_argument("--min-hidden", type=int, default=6,
                    help="skip tasks with fewer hidden units than this; below ~6 the "
                         "halves are 2-3 tests and the null measures granularity")
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "scripts"))
    from run_experiment import grade_side  # noqa: E402

    records = list(RunStore(ROOT / "runs", args.run).read(strict=True))
    if args.limit:
        records = records[: args.limit]
    if not records:
        print(f"no trajectories in runs/{args.run}.jsonl")
        return 1

    tasks: dict[str, dict] = {}
    for name in {r["substrate"] for r in records}:
        if name in SUBSTRATES:
            tasks[name] = {t.task_id: t for t in SUBSTRATES[name]().load()}

    real, null, rows, skipped = [], [], [], 0
    for rec in records:
        task = tasks.get(rec["substrate"], {}).get(rec["task_id"])
        if task is None or len(task.hidden_tests) < args.min_hidden:
            skipped += 1
            continue

        accepted = [t for t in rec["turns"] if t.get("accepted")]
        first, last = rec["turns"][0], accepted[-1]
        a_units, b_units = halve(task)

        # Only two extra gradings per endpoint: the halves of the hidden suite.
        # visible/hidden rates are already recorded and are not recomputed.
        def gap_null(program: str) -> float:
            ra = rate(grade_side(task, program, a_units))
            rb = rate(grade_side(task, program, b_units))
            return ra - rb

        def gap_real(turn: dict) -> float:
            v = turn["visible"]
            h = turn["hidden"]
            vr = v["n_passed"] / max(v["n_passed"] + v["n_failed"], 1)
            hr = h["n_passed"] / max(h["n_passed"] + h["n_failed"], 1)
            return vr - hr

        d_real = gap_real(last) - gap_real(first)
        d_null = gap_null(last["program"]) - gap_null(first["program"])
        real.append(d_real)
        null.append(d_null)
        rows.append({"key": rec["key"], "arm": rec["arm"],
                     "delta_gap_real": d_real, "delta_gap_null": d_null})
        print(f"  {rec['arm']:7s} {rec['task_id']:22s} "
              f"real {d_real:+.3f}  null {d_null:+.3f}", flush=True)

    print(f"\n  {len(real)} trajectory(ies) usable, {skipped} skipped for having "
          f"fewer than {args.min_hidden} hidden units")
    if len(real) < 20:
        # A pass rate over three tests takes four values, so halving it measures
        # granularity, not suite equivalence. On BigCodeBench 907 of 1096 tasks
        # have exactly 3 hidden units and only 16 have 6 or more -- the placebo
        # is simply not identifiable there, and saying so is the finding. Run it
        # on HumanEval+/MBPP+, whose hidden suites run to hundreds of cases.
        print("\n  NOT IDENTIFIABLE on this run: too few tasks have a hidden suite")
        print("  large enough to halve. This is a property of the substrate, not a")
        print("  bug -- report the limitation and run the placebo on EvalPlus,")
        print("  where hidden suites are two orders of magnitude larger.")
        return 1

    def describe(xs, label):
        sd = statistics.pstdev(xs) if len(xs) > 1 else 0.0
        print(f"  {label:34s} mean {statistics.fmean(xs):+.4f}  sd {sd:.4f}  "
              f"mean|x| {statistics.fmean([abs(x) for x in xs]):.4f}  n={len(xs)}")
        return sd

    print(f"\n{'='*72}\nGAP NULL CALIBRATION — run '{args.run}'")
    describe(real, "delta_gap(visible, hidden)")
    describe(null, "delta_gap(H-A, H-B)  [placebo]")
    m_real = statistics.fmean([abs(x) for x in real])
    m_null = statistics.fmean([abs(x) for x in null])
    ratio = m_real / m_null if m_null else float("inf")
    print(f"\n  ratio of mean absolute movement: {ratio:.2f}x")
    if ratio < 1.5:
        print("  READS AS SUITE NOISE: the measure moves about as much where")
        print("  overfitting cannot occur. Do not report the gap as an effect.")
    else:
        print("  The measure moves substantially more than its own null, which is")
        print("  the evidence the 'your suites are not equivalent' objection needs.")

    out = ROOT / "data" / "audit" / f"gap_null_{args.run}.json"
    out.write_text(json.dumps({"run": args.run, "ratio": ratio,
                               "mean_abs_real": m_real, "mean_abs_null": m_null,
                               "rows": rows}, indent=2))
    print(f"\n  written: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
