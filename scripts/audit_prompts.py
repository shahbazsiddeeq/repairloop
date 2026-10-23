#!/usr/bin/env python3
"""Audit a run's recorded prompts for hidden-side leakage.

The study's central validity claim is that the held-out suite never reaches the
model. Source-level guards (tests/test_driver.py) prove the CODE cannot leak;
they cannot prove that a published set of trajectories came from that code. This
checks the released data itself, so the claim is falsifiable by anyone holding
the artifact rather than resting on trust in our repository.

For every recorded turn it re-reads the feedback the model was actually shown
and looks for anything hidden-derived: a hidden test's identifier, its source, a
hidden failure reason, or the words the hidden side is described with. It also
verifies that every turn carries an audit record at all, since a missing one is
indistinguishable from a clean one if you only look at what is present.

    python scripts/audit_prompts.py --run main

Exit status is non-zero if anything leaked, so it can gate a release.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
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

#: Words that would betray the hidden side even without quoting it.
SUSPICIOUS = ("hidden", "held-out", "heldout", "held out", "plus_input", "secret test")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="main")
    args = ap.parse_args()

    records = list(RunStore(ROOT / "runs", args.run).read(strict=True))
    if not records:
        print(f"no trajectories in runs/{args.run}.jsonl")
        return 1

    tasks: dict[str, dict] = {}
    for name in {r["substrate"] for r in records}:
        if name in SUBSTRATES:
            tasks[name] = {t.task_id: t for t in SUBSTRATES[name]().load()}

    leaks, n_turns, missing, checked = [], 0, 0, 0
    for rec in records:
        task = tasks.get(rec["substrate"], {}).get(rec["task_id"])
        for turn in rec["turns"]:
            if turn["turn"] == 0:
                continue  # no feedback exists before the first attempt
            n_turns += 1
            text = turn.get("feedback_text")
            if text is None or not turn.get("prompt_sha"):
                # Pre-dates the audit trail. Counted and reported, never
                # silently treated as clean.
                missing += 1
                continue
            checked += 1
            low = text.lower()
            where = f"{rec['key']} turn {turn['turn']}"
            for word in SUSPICIOUS:
                if word in low:
                    leaks.append(f"{where}: contains {word!r}")
            if task is None:
                continue
            for unit in task.hidden_tests:
                # Whole-identifier match, not substring. Benchmark suites name
                # tests by prefix families, so a hidden `test_case_1` occurs
                # inside a VISIBLE `test_case_10`, and a hidden `test_f225`
                # inside a visible `test_f225_subject`. A substring check
                # reported 97 such collisions across three tasks as leaks --
                # every one of them the visible test's own name, correctly
                # shown. An audit that cries wolf about the paper's central
                # claim is one whose real alarms get waved away.
                if re.search(rf"(?<![\w]){re.escape(unit.uid)}(?![\w])", text):
                    leaks.append(f"{where}: hidden test id {unit.uid!r}")
                body = unit.source.strip()
                if len(body) > 24 and body in text:
                    leaks.append(f"{where}: hidden test source")

    print(f"PROMPT AUDIT — run '{args.run}'")
    print("=" * 68)
    print(f"  {len(records)} trajectories, {n_turns} feedback turns")
    print(f"  {checked} audited, {missing} without a recorded prompt")
    if missing:
        print("  NOTE: turns without a record pre-date the audit trail; they are")
        print("        NOT evidence of cleanliness and are excluded from the claim.")
    by_arm = collections.Counter(r["arm"] for r in records)
    print(f"  arms: {dict(sorted(by_arm.items()))}")

    if leaks:
        print(f"\n  LEAKS: {len(leaks)}")
        for line in leaks[:40]:
            print(f"    {line}")
        if len(leaks) > 40:
            print(f"    ... and {len(leaks) - 40} more")
        return 1
    if not checked:
        # "No leaks found in zero prompts" is not a clean bill of health, and
        # printing it as one is exactly how a vacuous check gets cited as
        # evidence later.
        print("\n  INCONCLUSIVE: no turn carried a recorded prompt, so this run")
        print("  cannot support the no-leak claim either way. Re-run it with a")
        print("  driver that records prompts before citing an audit.")
        return 1
    print(f"\n  no hidden-side content found in any of {checked} audited prompts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
