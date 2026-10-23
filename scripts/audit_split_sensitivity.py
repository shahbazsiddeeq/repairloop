#!/usr/bin/env python
"""How much do the BigCodeBench conclusions depend on the one hash split?

The main experiment uses one deterministic split (units ordered by
SHA-256(task_id::uid), first half visible). A reviewer asked what a different
split would change. Rerunning trajectories under new splits would cost the
full experiment again, but two questions are answerable offline, because a
split is only a PARTITION of test units whose per-unit outcomes we can grade
once and recombine:

  1. Stratum stability. Regrade every cell's shared turn-0 program against
     the FULL suite with per-unit results, then recompute the stratum under k
     alternative salted splits. Stratum membership is what the analysis
     conditions on, so its churn bounds how much the split choice steers the
     experiment's population.

  2. Endpoint stability for regradeable arms. The deployed programs of the N
     and EXEC-F arms are fixed artifacts; regrading them under each salt asks
     whether the silent_wrong ordering (N above EXEC-F) survives when only
     the grading partition changes. Caveat, stated in the paper: EXEC-F's
     BEHAVIOR was driven by the original visible half, so this holds the
     trajectory fixed and varies the measurement, not the treatment.

Phase --grade executes each unique (task, program) against the full suite in
a worker pool, appending per-unit results to data/audit/split_sens_grades.jsonl
(resumable: existing keys are skipped). Phase --analyse is pure bookkeeping
over that file and writes data/audit/split_sensitivity.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from repairloop.store.checkpoint import RunStore  # noqa: E402
from run_experiment import SUBSTRATES  # noqa: E402

GRADES = ROOT / "data" / "audit" / "split_sens_grades.jsonl"
OUT = ROOT / "data" / "audit" / "split_sensitivity.json"
SALTS = ["s1", "s2", "s3", "s4"]


def psha(program: str) -> str:
    return hashlib.sha256(program.encode()).hexdigest()[:16]


def collect_jobs() -> list[tuple[str, str, str]]:
    """(task_id, psha, program) for every program we need per-unit grades of."""
    jobs: dict[tuple[str, str], str] = {}
    for rec in RunStore(ROOT / "runs", "prescreen-final").read(strict=True):
        prog = rec.get("turn0_program")
        if prog and rec["substrate"] == "bigcodebench-full":
            jobs[(rec["task_id"], psha(prog))] = prog
    for rec in RunStore(ROOT / "runs", "main").read(strict=True):
        if rec["arm"] not in ("N", "EXEC-F"):
            continue
        accepted = [t for t in rec["turns"] if t.get("accepted")]
        prog = accepted[-1]["program"]
        jobs[(rec["task_id"], psha(prog))] = prog
    return [(t, h, p) for (t, h), p in sorted(jobs.items())]


_W: dict = {}


def _init_worker() -> None:
    _W["tasks"] = {t.task_id: t
              for t in SUBSTRATES["bigcodebench-full"]().load()}


def _grade(job: tuple[str, str, str]) -> dict | None:
    """A job is the unit of failure: an exception must not kill the pool."""
    task_id, h, program = job
    try:
        from repairloop.grading.runner import run_bigcodebench_side

        task = _W["tasks"].get(task_id)
        if task is None:
            return None
        units = tuple(task.visible_tests) + tuple(task.hidden_tests)
        res = run_bigcodebench_side(task, program, units, timeout_s=90.0)
        return {"task_id": task_id, "psha": h, "status": res.status,
                "passed": sorted(res.passed),
                "failed": sorted(res.failed)}
    except BaseException as exc:  # noqa: BLE001 -- deliberately total
        return {"task_id": task_id, "psha": h,
                "status": f"grader_error: {type(exc).__name__}",
                "passed": [], "failed": []}


def phase_grade(workers: int) -> int:
    done = set()
    if GRADES.exists():
        with GRADES.open() as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # torn final line from an interrupt
                done.add((r["task_id"], r["psha"]))
    jobs = [j for j in collect_jobs() if (j[0], j[1]) not in done]
    print(f"{len(done)} graded already, {len(jobs)} to grade", flush=True)
    if not jobs:
        return 0
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    n = 0
    with GRADES.open("a") as out, ctx.Pool(workers, initializer=_init_worker) as pool:
        for res in pool.imap_unordered(_grade, jobs, chunksize=4):
            if res is None:
                continue
            out.write(json.dumps(res, sort_keys=True) + "\n")
            out.flush()
            n += 1
            if n % 200 == 0:
                print(f"  [{n}/{len(jobs)}]", flush=True)
    print(f"graded {n}")
    return 0


def salted_split(task, salt: str | None) -> tuple[set, set]:
    uids = [u.uid for u in tuple(task.visible_tests) + tuple(task.hidden_tests)]
    if salt is None:
        return ({u.uid for u in task.visible_tests},
                {u.uid for u in task.hidden_tests})
    order = sorted(uids, key=lambda u: hashlib.sha256(
        f"{salt}::{task.task_id}::{u}".encode()).hexdigest())
    k = len(order) // 2
    return set(order[:k]), set(order[k:])


def stratum(passed: set, vis: set, hid: set) -> str:
    v_fail = bool(vis - passed)
    h_fail = bool(hid - passed)
    if v_fail and h_fail:
        return "repairable"
    if v_fail:
        return "signal_only"
    if h_fail:
        return "silent_wrong"
    return "saturated"


def phase_analyse() -> int:
    tasks = {t.task_id: t for t in SUBSTRATES["bigcodebench-full"]().load()}
    grades: dict[tuple[str, str], set] = {}
    with GRADES.open() as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            grades[(r["task_id"], r["psha"])] = set(r["passed"])

    splits = {None: {}, **{s: {} for s in SALTS}}
    for tid, task in tasks.items():
        for s in splits:
            splits[s][tid] = salted_split(task, s)

    # 1. stratum stability over every screened turn-0 program
    churn: dict = {s: Counter() for s in SALTS}
    recorded_agree = Counter()
    turn0: dict[str, dict] = defaultdict(dict)
    for rec in RunStore(ROOT / "runs", "prescreen-final").read(strict=True):
        if rec["substrate"] != "bigcodebench-full" or not rec.get("turn0_program"):
            continue
        key = (rec["task_id"], psha(rec["turn0_program"]))
        if key not in grades or rec["task_id"] not in tasks:
            continue
        passed = grades[key]
        vis, hid = splits[None][rec["task_id"]]
        orig = stratum(passed, vis, hid)
        recorded_agree[orig == rec.get("stratum")] += 1
        for s in SALTS:
            vis_s, hid_s = splits[s][rec["task_id"]]
            churn[s][(orig, stratum(passed, vis_s, hid_s))] += 1
        turn0[rec["task_id"]][rec["model"]] = passed

    # 2. endpoint stability for the regradeable arms
    endpoints: dict = {s: defaultdict(lambda: [0, 0]) for s in [None, *SALTS]}
    for rec in RunStore(ROOT / "runs", "main").read(strict=True):
        if rec["arm"] not in ("N", "EXEC-F") or rec["task_id"] not in tasks:
            continue
        t0 = turn0.get(rec["task_id"], {}).get(rec["model"])
        accepted = [t for t in rec["turns"] if t.get("accepted")]
        key = (rec["task_id"], psha(accepted[-1]["program"]))
        if t0 is None or key not in grades:
            continue
        deployed = grades[key]
        vis0, hid0 = splits[None][rec["task_id"]]
        orig_sw = stratum(t0, vis0, hid0) == "silent_wrong"
        for s in [None, *SALTS]:
            vis, hid = splits[s][rec["task_id"]]
            if stratum(t0, vis, hid) != "silent_wrong":
                continue
            a = endpoints[s][rec["arm"]]
            a[0] += int(not (hid - deployed))
            a[1] += 1
            # The clean robustness subset: silent_wrong under BOTH splits, so
            # the arm's actual visible side really did pass at turn 0.
            if orig_sw:
                b = endpoints[s][rec["arm"] + "/both"]
                b[0] += int(not (hid - deployed))
                b[1] += 1

    out = {"salts": SALTS, "recorded_stratum_agreement": dict(
        (str(k), v) for k, v in recorded_agree.items()), "churn": {}, "silent_wrong_endpoints": {}}
    print("SPLIT SENSITIVITY — bigcodebench-full")
    tot = sum(recorded_agree.values())
    print(f"turn-0 regrade agrees with recorded stratum: "
          f"{recorded_agree[True]}/{tot} "
          f"({recorded_agree[True]/max(tot,1):.1%})")
    for s in SALTS:
        same = sum(v for (a, b), v in churn[s].items() if a == b)
        n = sum(churn[s].values())
        moved = Counter()
        for (a, b), v in churn[s].items():
            if a != b:
                moved[f"{a}->{b}"] += v
        out["churn"][s] = {"same": same, "total": n,
                           "moves": dict(moved.most_common())}
        print(f"salt {s}: stratum unchanged {same}/{n} ({same/n:.1%}); "
              f"top moves {moved.most_common(3)}")
    for s in [None, *SALTS]:
        row = {}
        for arm in ("N", "EXEC-F", "N/both", "EXEC-F/both"):
            ok, n = endpoints[s][arm]
            row[arm] = {"endpoint": round(ok / n, 4) if n else None, "n": n}
        out["silent_wrong_endpoints"][s or "orig"] = row
        print(f"silent_wrong ({s or 'orig'}): "
              + "  ".join(f"{a} {row[a]['endpoint']} (n={row[a]['n']})"
                          for a in row))
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("written:", OUT.relative_to(ROOT))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.grade:
        rc = phase_grade(args.workers)
        if rc:
            return rc
    if args.analyse:
        return phase_analyse()
    if not args.grade:
        ap.error("pass --grade, --analyse, or both")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
