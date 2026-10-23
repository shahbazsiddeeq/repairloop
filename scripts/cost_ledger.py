#!/usr/bin/env python
"""Token and cost ledger per run store and model, from the recorded turns.

Prompt and completion tokens are summed separately over every turn of every
trajectory in each run store (turn 0 included as recorded; the shared turn-0
attempt of the main run is the prescreen's and is recorded in each of a cell's
trajectories, so a per-cell column counts it once). USD is estimated from the
list prices recorded in configs/final.json's notes at the time of the runs:
Sonnet-5 2.00/10.00, Qwen3-Coder-Next 0.12/0.80, GPT-OSS-120B 0.03/0.17 per
million prompt/completion tokens. Output: data/audit/cost_ledger.json.

    python scripts/cost_ledger.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from repairloop.store.checkpoint import RunStore  # noqa: E402

PRICE = {"frontier": (2.00, 10.00), "code-open": (0.12, 0.80), "small-open": (0.03, 0.17)}


def main() -> None:
    ledger: dict = {"prices_usd_per_million": {k: {"prompt": v[0], "completion": v[1]} for k, v in PRICE.items()}, "runs": {}}
    grand = defaultdict(float)
    for store in sorted(ROOT.glob("runs/*.jsonl")):
        run = store.stem
        agg = defaultdict(lambda: defaultdict(int)); seen_turn0 = set()
        for r in RunStore(ROOT / "runs", run).read(strict=True):
            if "turns" not in r:
                continue
            m = r["model"]; a = agg[m]; a["trajectories"] += 1
            for t in r["turns"]:
                pt, ct = t.get("prompt_tokens", 0), t.get("completion_tokens", 0)
                if t["turn"] == 0:
                    a["turn0_prompt_recorded"] += pt; a["turn0_completion_recorded"] += ct
                    key = (r["task_id"], m)
                    if key not in seen_turn0:
                        seen_turn0.add(key); a["turn0_prompt_once_per_cell"] += pt; a["turn0_completion_once_per_cell"] += ct
                else:
                    a["feedback_prompt"] += pt; a["feedback_completion"] += ct
        out = {}
        for m, a in agg.items():
            pp, cp = PRICE.get(m, (0.0, 0.0))
            prompt = a["feedback_prompt"] + a["turn0_prompt_once_per_cell"]
            comp = a["feedback_completion"] + a["turn0_completion_once_per_cell"]
            usd = (prompt * pp + comp * cp) / 1e6
            out[m] = dict(a) | {"distinct_prompt_tokens": prompt, "distinct_completion_tokens": comp,
                                "recorded_total": a["feedback_prompt"] + a["feedback_completion"] + a["turn0_prompt_recorded"] + a["turn0_completion_recorded"],
                                "estimated_usd": round(usd, 2)}
            grand["usd"] += usd; grand["distinct_tokens"] += prompt + comp
        ledger["runs"][run] = out
    ledger["grand_total"] = {"estimated_usd": round(grand["usd"], 2), "distinct_tokens": int(grand["distinct_tokens"])}
    (ROOT / "data" / "audit" / "cost_ledger.json").write_text(json.dumps(ledger, indent=1))
    print("wrote data/audit/cost_ledger.json; grand total", ledger["grand_total"])


if __name__ == "__main__":
    main()
