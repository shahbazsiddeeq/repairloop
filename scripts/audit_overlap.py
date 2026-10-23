#!/usr/bin/env python3
"""M1 overlap audit: are any two tasks the same problem in disguise?

Two concerns, both about double counting rather than secrecy:

  * WITHIN a substrate -- duplicated tasks would give one problem two votes in
    every statistic.
  * ACROSS substrates -- HumanEval+, MBPP+ and BigCodeBench have separate
    origins, but if a task appears in two of them, "replicates across
    substrates" would partly mean "the same task twice".

Method mirrors the audit style used in prior benchmark work: normalized
character-level similarity (difflib ratio) over prompts and over reference
solutions, with a prespecified threshold. Pairs at or above the threshold are
reported for manual review; the released report is part of the artifact.

Training-data contamination (were these benchmarks in a model's training set?)
is a DIFFERENT question that no similarity scan can answer; it is addressed in
the paper's threats section, not here.

    python scripts/audit_overlap.py
"""

from __future__ import annotations

import json
import re
import sys
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repairloop.substrates.bigcodebench import BigCodeBenchHard  # noqa: E402
from repairloop.substrates.evalplus import HumanEvalPlus, MbppPlus  # noqa: E402

UP = ROOT / "data" / "upstream"

#: Prespecified before the scan ran (same threshold family as prior audits).
THRESHOLD = 0.70


def normalize(text: str) -> str:
    """Collapse whitespace and case so formatting differences don't hide overlap."""
    return re.sub(r"\s+", " ", text).strip().lower()


def similarity(a: str, b: str) -> float:
    m = SequenceMatcher(None, a, b)
    # quick bounds first: real_quick_ratio >= quick_ratio >= ratio, so if the
    # cheap upper bound is already below threshold the pair cannot match.
    if m.real_quick_ratio() < THRESHOLD or m.quick_ratio() < THRESHOLD:
        return 0.0
    return m.ratio()


def main() -> int:
    subs = [
        BigCodeBenchHard(UP / "bigcodebench-hard-v0.1.4.parquet"),
        HumanEvalPlus(UP / "HumanEvalPlus-v0.1.10.jsonl.gz"),
        MbppPlus(UP / "MbppPlus-v0.2.0.jsonl.gz"),
    ]
    corpora = {}
    for s in subs:
        corpora[s.name] = [
            {
                "task_id": t.task_id,
                "prompt": normalize(t.prompt),
                "solution": normalize(t.reference_solution or ""),
            }
            for t in s.load()
        ]

    report: dict = {"threshold": THRESHOLD, "within": {}, "across": {}, "flagged_pairs": []}

    def scan(pairs, label):
        worst = 0.0
        hits = []
        for a, b in pairs:
            for field in ("prompt", "solution"):
                sim = similarity(a[field], b[field])
                worst = max(worst, sim)
                if sim >= THRESHOLD:
                    hits.append(
                        {
                            "pair": [a["task_id"], b["task_id"]],
                            "field": field,
                            "similarity": round(sim, 3),
                            "scope": label,
                        }
                    )
        return worst, hits

    for name, corpus in corpora.items():
        worst, hits = scan(combinations(corpus, 2), f"within:{name}")
        report["within"][name] = {"max_similarity": round(worst, 3), "n_flagged": len(hits)}
        report["flagged_pairs"] += hits
        print(f"within {name}: max={worst:.3f}, flagged={len(hits)}")

    for (na, ca), (nb, cb) in combinations(corpora.items(), 2):
        pairs = ((a, b) for a in ca for b in cb)
        worst, hits = scan(pairs, f"across:{na}~{nb}")
        report["across"][f"{na}~{nb}"] = {"max_similarity": round(worst, 3), "n_flagged": len(hits)}
        report["flagged_pairs"] += hits
        print(f"across {na} ~ {nb}: max={worst:.3f}, flagged={len(hits)}")

    out = ROOT / "data" / "audit" / "overlap_report.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nreport written: {out.relative_to(ROOT)}")

    n = len(report["flagged_pairs"])
    print(f"{'PASS -- no pair at or above threshold' if n == 0 else f'{n} pair(s) flagged for manual review'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
