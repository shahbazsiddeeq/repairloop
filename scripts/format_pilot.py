#!/usr/bin/env python3
"""Format pilot: can a candidate model's output survive the loop at all?

The study measures repair of plausible-but-wrong programs. A model whose code
is fine but whose *response* does not arrive intact — truncated, wrapped in a
reasoning trace, or emitted with no fenced block — fails for a reason that has
nothing to do with repair, and pooling that with genuine wrongness would produce
a mixture rather than an estimate.

Published evidence says this is a real risk for at least one candidate: an
independent harness measured 79.1% well-formed responses with 77 malformed, yet
ZERO syntax errors — the Python was clean, it just did not reach the harness.
A separate result reports that under greedy decoding 81% of prompts fall into
unrecoverable repetition loops, which matters because greedy is exactly the
determinism setting a study like this would choose.

So this is a gate, not a diagnostic. Four rates per model, and a candidate is
accepted only if extraction and AST-validity both clear 99%:

  1. extractable  -- a fenced block is recoverable from the response
  2. ast_valid    -- the extracted block parses as Python
  3. truncated    -- finish_reason == length (thinking models' usual failure)
  4. leaked       -- reasoning-trace text appears in the content

    python scripts/format_pilot.py --config configs/models-candidates.json --tasks 40
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from repairloop.loop.driver import SYSTEM_PROMPT  # noqa: E402
from repairloop.loop.model import Message, extract_program  # noqa: E402
from repairloop.store.checkpoint import RunStore  # noqa: E402
from repairloop.util.env import load_dotenv, require  # noqa: E402
from run_experiment import SUBSTRATES, build_models  # noqa: E402

#: Markers that a reasoning trace has leaked into the answer channel.
_LEAK = re.compile(
    r"<\|?(?:channel|analysis|reasoning|think)\|?>|^\s*(?:Thought|Reasoning):",
    re.IGNORECASE | re.MULTILINE,
)
_FENCE = re.compile(r"```", re.MULTILINE)


def check(task, model, max_tokens: int = 2048) -> dict:
    messages = [
        Message("system", SYSTEM_PROMPT),
        Message("user", f"Complete the following Python task.\n\n{task.prompt}\n\n"
                        "Return the complete program."),
    ]
    try:
        c = model.complete(messages, max_tokens=max_tokens)
    except Exception as exc:  # an API refusal is itself a format outcome
        return {"key": f"{task.task_id}::{model.name}", "task_id": task.task_id,
                "model": model.name, "error": str(exc)[:200], "extractable": False,
                "ast_valid": False, "truncated": False, "leaked": False, "tokens": 0}

    program = extract_program(c.text)
    extractable = bool(_FENCE.search(c.text)) or bool(program.strip())
    try:
        ast.parse(program)
        ast_valid = True
    except SyntaxError:
        ast_valid = False
    return {
        "key": f"{task.task_id}::{model.name}",
        "task_id": task.task_id,
        "model": model.name,
        "extractable": extractable,
        "ast_valid": ast_valid,
        "truncated": c.truncated,
        "leaked": bool(_LEAK.search(c.text)),
        "empty_content": not c.text.strip(),
        "tokens": c.total_tokens,
        "chars": len(c.text),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--substrate", default="bigcodebench-full")
    ap.add_argument("--tasks", type=int, default=40)
    ap.add_argument("--sample-seed", type=int, default=20260817)
    ap.add_argument("--run-id", default="format-pilot")
    args = ap.parse_args()

    load_dotenv()
    config = json.loads(args.config.read_text())
    models = build_models(config, dry_run=False)
    require(*{m.api_key_env for m in models if hasattr(m, "api_key_env")})

    tasks = list(SUBSTRATES[args.substrate]().load())
    rng = random.Random(f"{args.sample_seed}:format")
    tasks = sorted(rng.sample(tasks, args.tasks), key=lambda t: t.task_id)

    store = RunStore(ROOT / "runs", args.run_id)
    store.write_manifest({"purpose": "format/output-envelope gate",
                          "models": [m.describe() for m in models],
                          "substrate": args.substrate, "tasks": args.tasks})
    done = store.completed_keys()

    for task in tasks:
        for model in models:
            if f"{task.task_id}::{model.name}" in done:
                continue
            rec = check(task, model)
            store.append(rec)
            flag = "ok" if rec["extractable"] and rec["ast_valid"] else "BAD"
            if flag == "BAD" or rec["truncated"] or rec["leaked"]:
                print(f"  {task.task_id:20s} {model.name:12s} {flag} "
                      f"trunc={rec['truncated']} leak={rec['leaked']} "
                      f"{rec.get('error','')[:60]}", flush=True)

    recs = list(store.read())
    by = defaultdict(list)
    for r in recs:
        by[r["model"]].append(r)

    print(f"\n{'='*72}\nFORMAT GATE  (accept only at >=99% extractable AND ast_valid)\n")
    print(f"  {'model':13s} {'n':>4s} {'extract':>8s} {'ast_ok':>8s} {'trunc':>7s} "
          f"{'leak':>6s} {'empty':>6s} {'tok/gen':>8s}  verdict")
    for model, rs in sorted(by.items()):
        n = len(rs)
        ex = 100 * sum(r["extractable"] for r in rs) / n
        av = 100 * sum(r["ast_valid"] for r in rs) / n
        tr = 100 * sum(r["truncated"] for r in rs) / n
        lk = 100 * sum(r["leaked"] for r in rs) / n
        em = 100 * sum(r.get("empty_content", False) for r in rs) / n
        tok = sum(r["tokens"] for r in rs) / n
        verdict = "PASS" if ex >= 99 and av >= 99 else "REJECT"
        print(f"  {model:13s} {n:4d} {ex:7.1f}% {av:7.1f}% {tr:6.1f}% "
              f"{lk:5.1f}% {em:5.1f}% {tok:8.0f}  {verdict}")

    out = ROOT / "data" / "audit" / "format_pilot_summary.json"
    out.write_text(json.dumps({m: {
        "n": len(rs),
        "extractable_pct": round(100 * sum(r["extractable"] for r in rs) / len(rs), 2),
        "ast_valid_pct": round(100 * sum(r["ast_valid"] for r in rs) / len(rs), 2),
        "truncated_pct": round(100 * sum(r["truncated"] for r in rs) / len(rs), 2),
        "leaked_pct": round(100 * sum(r["leaked"] for r in rs) / len(rs), 2),
    } for m, rs in by.items()}, indent=2, sort_keys=True))
    print(f"\nwritten: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
