#!/usr/bin/env python3
"""Pre-flight and post-run integrity checks.

Run this before spending money and before trusting an analysis. It exits
non-zero on any problem so it can gate a milestone in CI or a shell pipeline.

    python scripts/verify.py design
    python scripts/verify.py splits
    python scripts/verify.py run runs            # every log in the directory
    python scripts/verify.py run runs/main.jsonl # or one specific log
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json

from repairloop.loop.arms import ARMS, PLANNED_CONTRASTS, ARMS_BY_KEY, validate_registry
from repairloop.store.checkpoint import RunStore

ROOT = Path(__file__).resolve().parents[1]


def _report(title: str, problems: list[str]) -> bool:
    if problems:
        print(f"[FAIL] {title}")
        for p in problems:
            print(f"       - {p}")
        return False
    print(f"[ OK ] {title}")
    return True


def verify_design() -> bool:
    ok = _report("arm registry / factorial complete", validate_registry())

    # Each planned contrast must vary exactly one factor, or its estimate is
    # not attributable to either the channel or the policy.
    bad = []
    for a_key, b_key, question in PLANNED_CONTRASTS:
        a, b = ARMS_BY_KEY[a_key], ARMS_BY_KEY[b_key]
        n = (a.channel != b.channel) + (a.policy != b.policy)
        if n != 1:
            bad.append(f"{a_key} vs {b_key} varies {n} factors ({question})")
    ok &= _report("planned contrasts vary exactly one factor", bad)

    print(f"\n       arms: {', '.join(a.key for a in ARMS)}")
    print(f"       contrasts: {len(PLANNED_CONTRASTS)} (Holm-corrected family)")
    return ok


def verify_run(run_dir: Path) -> bool:
    # Accept a directory, a log file, or a bare run id. The documented form was
    # `runs/<run_id>`, which is none of those -- it matched no glob, so the
    # check reported "no run logs" and FAILED on a perfectly healthy store.
    # A verifier that fails on correct input teaches people to ignore it.
    if run_dir.is_dir():
        logs = sorted(run_dir.glob("*.jsonl"))
    else:
        candidate = run_dir if run_dir.suffix == ".jsonl" else run_dir.with_suffix(".jsonl")
        logs = [candidate] if candidate.exists() else []
        run_dir = candidate.parent
    if not logs:
        print(f"[FAIL] no run logs matching {run_dir}")
        return False
    ok = True
    for log in logs:
        store = RunStore(run_dir, log.stem)
        problems = store.verify()
        n = len(store.completed_keys())
        ok &= _report(f"{log.name}: {n} completed units", problems)
        if not store.manifest_path.exists():
            ok &= _report(
                f"{log.name}: manifest present",
                ["missing manifest -- run provenance cannot be established"],
            )

    # A manifest with no log is a run that was started and produced nothing, or
    # a log that was deleted. Either way it is a claim about work that does not
    # exist, and iterating logs alone can never see it.
    orphans = sorted(m.name for m in run_dir.glob("*.manifest.json")
                     if not (run_dir / f"{m.name[:-len('.manifest.json')]}.jsonl").exists())
    if orphans:
        # WARN, not FAIL: an orphan describes absent work rather than corrupting
        # present work. Printing [FAIL] beside an overall PASS makes the report
        # contradict itself, which is how people learn to skim past it.
        print("[WARN] orphan manifest(s) -- a run that recorded provenance but "
              "produced no log")
        for name in orphans:
            print(f"       - {name}")
    return ok


def verify_splits() -> bool:
    """Rebuild every split in memory and diff it against the frozen manifest.

    This is the check that catches the failure the whole artifact rests on:
    CODE AND FROZEN DATA SILENTLY DIVERGING. A split is generated from upstream
    by a deterministic rule, and every trajectory records the fingerprint it was
    graded against -- but nothing verified that today's code still produces
    yesterday's fingerprints. An edit to the split rule, an upstream revision,
    or a changed exclusion set would all leave the manifests describing a split
    the code no longer builds, and every downstream number would be attributed
    to the wrong ground truth.

    It is separate from `design` because it reads upstream data, which a fresh
    clone has to fetch first.
    """
    from repairloop.substrates.bigcodebench import BigCodeBenchFull, BigCodeBenchHard
    from repairloop.substrates.evalplus import HumanEvalPlus, MbppPlus

    up = ROOT / "data" / "upstream"
    builders = {
        "bigcodebench-full": lambda: BigCodeBenchFull(up / "bigcodebench-full-v0.1.4.parquet"),
        "bigcodebench-hard": lambda: BigCodeBenchHard(up / "bigcodebench-hard-v0.1.4.parquet"),
        "humanevalplus": lambda: HumanEvalPlus(up / "HumanEvalPlus-v0.1.10.jsonl.gz"),
        "mbppplus": lambda: MbppPlus(up / "MbppPlus-v0.2.0.jsonl.gz"),
    }

    problems: list[str] = []
    for name, build in builders.items():
        manifest_path = ROOT / "data" / "splits" / f"{name}.json"
        if not manifest_path.exists():
            continue
        frozen = {t["task_id"]: t["split_fingerprint"]
                  for t in json.loads(manifest_path.read_text())["tasks"]}
        try:
            live = {t.task_id: t.split_fingerprint for t in build().load()}
        except FileNotFoundError:
            problems.append(f"{name}: upstream missing -- run scripts/fetch_upstream.py")
            continue

        gone = sorted(set(frozen) - set(live))
        extra = sorted(set(live) - set(frozen))
        drifted = sorted(k for k in set(frozen) & set(live) if frozen[k] != live[k])
        if gone:
            problems.append(f"{name}: {len(gone)} frozen task(s) the code no longer "
                            f"produces, e.g. {gone[:3]}")
        if extra:
            problems.append(f"{name}: {len(extra)} task(s) the code produces that are "
                            f"not frozen, e.g. {extra[:3]}")
        if drifted:
            problems.append(f"{name}: {len(drifted)} FINGERPRINT MISMATCH(es) -- the "
                            f"split rule changed, e.g. {drifted[:3]}")
        if not (gone or extra or drifted):
            print(f"       {name}: {len(frozen)} tasks, fingerprints identical")

    return _report("frozen splits match what the code builds", problems)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("design", help="check the experimental design is structurally sound")
    sub.add_parser("splits", help="rebuild splits and diff against the frozen manifests")
    run = sub.add_parser("run", help="check a run log for damage and duplicated work")
    run.add_argument("run_dir", type=Path)
    args = ap.parse_args()

    if args.cmd == "design":
        ok = verify_design()
    elif args.cmd == "splits":
        ok = verify_splits()
    else:
        ok = verify_run(args.run_dir)
    print()
    print("PASS -- safe to proceed" if ok else "FAIL -- do not proceed until resolved")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
