#!/usr/bin/env python3
"""Build, verify and freeze the visible/hidden splits.

Writes one manifest per substrate to data/splits/. Once these are committed and
tagged (milestone M1) they are immutable: every trajectory is graded against
them, so changing a split after runs begin would silently invalidate everything
produced before the change.

    python scripts/build_splits.py --out data/splits
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repairloop.substrates.base import Task  # noqa: E402
from repairloop.substrates.bigcodebench import BigCodeBenchFull, BigCodeBenchHard  # noqa: E402
from repairloop.substrates.evalplus import HumanEvalPlus, MbppPlus  # noqa: E402

UPSTREAM = ROOT / "data" / "upstream"

SUBSTRATES = [
    BigCodeBenchFull(UPSTREAM / "bigcodebench-full-v0.1.4.parquet"),
    BigCodeBenchHard(UPSTREAM / "bigcodebench-hard-v0.1.4.parquet"),
    HumanEvalPlus(UPSTREAM / "HumanEvalPlus-v0.1.10.jsonl.gz"),
    MbppPlus(UPSTREAM / "MbppPlus-v0.2.0.jsonl.gz"),
]


def audit(tasks: list[Task]) -> list[str]:
    """Independent re-check of the split contract.

    The Task type already refuses to construct a leaking split, so this is a
    second, deliberately redundant pass: it re-derives the sets from the loaded
    objects instead of trusting that construction happened as intended.
    """
    problems: list[str] = []
    for t in tasks:
        v = {u.uid for u in t.visible_tests}
        h = {u.uid for u in t.hidden_tests}
        if v & h:
            problems.append(f"{t.task_id}: LEAK {sorted(v & h)}")
        if not v:
            problems.append(f"{t.task_id}: empty visible set")
        if not h:
            problems.append(f"{t.task_id}: empty hidden set")
        if len(v) != len(t.visible_tests) or len(h) != len(t.hidden_tests):
            problems.append(f"{t.task_id}: duplicate test uids within a side")
    return problems


def summarise(tasks: list[Task]) -> dict:
    vis = [len(t.visible_tests) for t in tasks]
    hid = [len(t.hidden_tests) for t in tasks]
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else 0  # noqa: E731
    return {
        "tasks": len(tasks),
        "visible_total": sum(vis),
        "hidden_total": sum(hid),
        "visible_min": min(vis) if vis else 0,
        "visible_median": med(vis),
        "hidden_min": min(hid) if hid else 0,
        "hidden_median": med(hid),
        "tasks_hidden_smaller_than_visible": sum(1 for a, b in zip(vis, hid) if b < a),
        # Independence of the hidden side, quantified. A hidden unit whose
        # source is byte-identical to a visible one is implied by feedback the
        # model already saw, so it is not fresh evidence. Zero for
        # BigCodeBench; small but non-zero for EvalPlus, where it follows from
        # upstream's own base/plus construction. Carried in the frozen manifest
        # so the bound is part of the artifact rather than a claim in prose.
        "duplicated_hidden_units": sum(t.duplicated_hidden_units for t in tasks),
        "tasks_with_duplicated_hidden": sum(1 for t in tasks if t.duplicated_hidden_units),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "splits")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    overall_ok = True
    for sub in SUBSTRATES:
        print(f"\n=== {sub.name} ===")
        try:
            tasks = list(sub.load())
        except FileNotFoundError as exc:
            print(f"  [SKIP] upstream data missing: {exc}")
            continue

        problems = sub.verify(tasks) + audit(tasks)
        stats = summarise(tasks)

        for k, v in stats.items():
            print(f"  {k}: {v}")

        exclusions = getattr(sub, "exclusions", [])
        if exclusions:
            print(f"  excluded: {len(exclusions)} task(s)")
            for e in exclusions:
                print(f"    - {e['task_id']}: {e['reason']} ({e['detail']})")

        if problems:
            overall_ok = False
            print(f"  [FAIL] {len(problems)} problem(s):")
            for p in problems[:10]:
                print(f"    - {p}")
        else:
            print("  [ OK ] split contract holds for every task")

        manifest = {
            "substrate": sub.name,
            "upstream_url": sub.upstream_url,
            "license": sub.license_id,
            "split_rule": sub.split_rule(),
            "stats": stats,
            "exclusions": exclusions,
            "uids_enumerated": sub.enumerate_uids,
            "uids_note": (
                "Per-test ids are listed because the assignment cannot be "
                "reconstructed from the rule alone."
                if sub.enumerate_uids
                else "Per-test ids are omitted: the rule is positional, so the "
                "per-side counts below determine the assignment exactly. The "
                "split_fingerprint is computed over the full id set regardless, "
                "so any upstream change is still detected."
            ),
            "tasks": [
                {
                    "task_id": t.task_id,
                    "split_fingerprint": t.split_fingerprint,
                    "n_visible": len(t.visible_tests),
                    "n_hidden": len(t.hidden_tests),
                    **(
                        {
                            "visible": [u.uid for u in t.visible_tests],
                            "hidden": [u.uid for u in t.hidden_tests],
                        }
                        if sub.enumerate_uids
                        else {}
                    ),
                }
                for t in sorted(tasks, key=lambda x: x.task_id)
            ],
        }
        path = args.out / f"{sub.name}.json"
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
        print(f"  written: {path.relative_to(ROOT)}")

    print("\n" + ("PASS -- splits frozen" if overall_ok else "FAIL -- do not tag M1"))
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
