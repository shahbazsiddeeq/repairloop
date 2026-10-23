#!/usr/bin/env python3
"""Run the factorial experiment (or a pilot slice of it).

Order of work per (task, model): generate turn 0 ONCE, then run all five arms
from that identical snapshot. Trajectories append to a RunStore as they finish,
so an interrupted run resumes having lost at most the in-flight call.

    # free: exercises the whole pipeline against a stub model, no API calls
    python scripts/run_experiment.py --dry-run --tasks 3

    # paid: costs money, refuses to start without an explicit budget ceiling
    python scripts/run_experiment.py --config configs/pilot.json --budget-tokens 2_000_000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repairloop.grading.quality import measure_cached  # noqa: E402
from repairloop.util.provenance import capture as capture_env  # noqa: E402
from repairloop.grading.runner import (  # noqa: E402
    grading_python,
    run_bigcodebench_side,
    run_evalplus_side_correctness,
)
from repairloop.feedback.formatters import CONTROL_WORDINGS, POST_GREEN_WORDINGS  # noqa: E402
from repairloop.loop.arms import ARMS, ARMS_BY_KEY  # noqa: E402
from repairloop.loop.driver import RepairLoop  # noqa: E402
from repairloop.loop.model import ModelClient, ScriptedModel  # noqa: E402
from repairloop.loop.anthropic_client import AnthropicModel  # noqa: E402
from repairloop.loop.openai_client import OpenAICompatibleModel  # noqa: E402
from repairloop.store.checkpoint import RunStore  # noqa: E402
from repairloop.substrates.bigcodebench import BigCodeBenchFull, BigCodeBenchHard  # noqa: E402
from repairloop.substrates.evalplus import HumanEvalPlus, MbppPlus  # noqa: E402
from repairloop.util.env import load_dotenv, require  # noqa: E402

UP = ROOT / "data" / "upstream"
CACHE = ROOT / "data" / "quality-cache"

SUBSTRATES = {
    "bigcodebench-full": lambda: BigCodeBenchFull(UP / "bigcodebench-full-v0.1.4.parquet"),
    "bigcodebench-hard": lambda: BigCodeBenchHard(UP / "bigcodebench-hard-v0.1.4.parquet"),
    "humanevalplus": lambda: HumanEvalPlus(UP / "HumanEvalPlus-v0.1.10.jsonl.gz"),
    "mbppplus": lambda: MbppPlus(UP / "MbppPlus-v0.2.0.jsonl.gz"),
}


def grade_side(task, program, units):
    """Dispatch to the substrate's grader.

    EvalPlus goes to the CORRECTNESS grader, not the execution-only one. The
    latter asks "does this run?", which is the right question when auditing a
    benchmark's own reference solutions and the wrong one when grading a
    model's attempt -- under it, a program that returns a confidently wrong
    answer without raising scored as fully passing. On HumanEval/0 a body of
    `return False` scored 7 of 7 visible tests.
    """
    if task.substrate.startswith("bigcodebench"):
        return run_bigcodebench_side(task, program, units, timeout_s=90.0)
    return run_evalplus_side_correctness(task, program, units, timeout_s=180.0)


def analyse(program):
    _report, lint, security = measure_cached(program, CACHE)
    return lint, security


def recorded_spend(store: RunStore) -> int:
    """Tokens already charged to this run, counted as BudgetGuard counts them.

    Turn 0 is generated once per cell but appears in all five arm records, so a
    raw sum over trajectories counts it five times. This mirrors the accounting
    in the run loop exactly -- if the two disagreed, resuming would either
    over- or under-state what the run has already spent.
    """
    by_cell: dict[tuple[str, str], list[dict]] = {}
    for rec in store.read():
        by_cell.setdefault((rec["task_id"], rec["model"]), []).append(rec)
    total = 0
    for recs in by_cell.values():
        t0 = recs[0]["turns"][0]
        turn0 = t0.get("prompt_tokens", 0) + t0.get("completion_tokens", 0)
        total += sum(r.get("total_tokens", 0) for r in recs) - (len(recs) - 1) * turn0
    return total


class BudgetGuard:
    """Hard stop on token spend, across the whole run rather than one process.

    A loop that silently overran its budget would be discovered only on the
    invoice, so the ceiling is enforced in the process that spends: the run
    halts cleanly, keeping every completed trajectory, rather than being killed
    part-way through one.

    It is seeded from what the run has ALREADY spent. Starting from zero on each
    invocation made the ceiling bound a process, not an experiment -- and this
    run is resumable and has already restarted once, so a crash loop could have
    spent an arbitrary multiple of the stated limit while every individual
    invocation reported itself comfortably within budget.
    """

    def __init__(self, max_tokens: int | None, already_spent: int = 0):
        self.max_tokens = max_tokens
        self.spent = already_spent
        self.carried = already_spent

    def add(self, tokens: int) -> None:
        self.spent += tokens

    @property
    def exhausted(self) -> bool:
        return self.max_tokens is not None and self.spent >= self.max_tokens


def build_models(config: dict, dry_run: bool) -> list[ModelClient]:
    if dry_run:
        # A stub that always returns a trivially-correct-looking program: the
        # point of a dry run is to exercise branching, gating, grading and
        # storage, not to produce meaningful scores.
        stub = "```python\ndef task_func(*a, **k):\n    return None\n```"
        return [ScriptedModel("dry-run-stub", [stub] * 10_000)]
    # `provider` selects the adapter; everything else is passed through, so a
    # new endpoint needs only a config entry.
    built: list[ModelClient] = []
    for spec in config["models"]:
        spec = dict(spec)
        provider = spec.pop("provider", "openai")
        if provider == "anthropic":
            built.append(AnthropicModel(**spec))
        elif provider in ("openai", "openrouter"):
            # OpenRouter serves the OpenAI /chat/completions shape, so the same
            # adapter covers it; only base_url and key env differ. Kept as a
            # distinct provider name so the manifest records which gateway a
            # model was reached through -- routing matters for reproducibility.
            spec.setdefault("base_url", "https://openrouter.ai/api/v1"
                            if provider == "openrouter" else "https://api.openai.com/v1")
            spec.setdefault("api_key_env", "OPENROUTER_API_KEY"
                            if provider == "openrouter" else "OPENAI_API_KEY")
            built.append(OpenAICompatibleModel(**spec))
        else:
            raise SystemExit(f"unknown provider {provider!r} for model {spec.get('name')!r}")
    return built


# --- parallel execution -------------------------------------------------
# The unit of parallel work is one (task, model) CELL, never a single arm.
# All five arms must branch from the same turn-0 program, so splitting a cell
# across workers would either regenerate turn 0 (breaking the pairing the
# causal claim rests on) or require sharing it between processes. Keeping the
# cell whole makes the invariant structural.
#
# Workers only COMPUTE; the parent is the sole writer to the store, preserving
# the single-writer property that keeps the append-only log coherent.

_WORKER = {}


def _init_worker(config: dict, horizon: int, substrate_name: str,
                 control_wording: str = "v1", post_green_wording: str = "v1",
                 newline_fix: bool = False, aligned_feedback: bool = False,
                 shuffle_arm_order: bool = False, sample_seed: int = 0) -> None:
    from repairloop.util.env import load_dotenv

    load_dotenv()
    _WORKER["models"] = {m.name: m for m in build_models(config, dry_run=False)}
    _WORKER["loop"] = RepairLoop(grade_side=grade_side, analyse=analyse, horizon=horizon,
                                 control_wording=control_wording,
                                 post_green_wording=post_green_wording,
                                 newline_fix=newline_fix, aligned_feedback=aligned_feedback)
    _WORKER["shuffle_arm_order"] = shuffle_arm_order
    _WORKER["sample_seed"] = sample_seed
    _WORKER["newline_fix"] = newline_fix
    _WORKER["tasks"] = {t.task_id: t for t in SUBSTRATES[substrate_name]().load()}


def _run_cell(job: tuple) -> list[dict]:
    """Run one cell, converting any failure into a reported skip.

    An exception raised here propagates through imap_unordered and kills the
    parent, taking every other worker with it. That is how a transient upstream
    rate limit ended a 30-hour run 210 trajectories in: one provider throttled,
    one cell raised, and the whole grid stopped. A cell is the unit of work, so
    it must also be the unit of failure -- the run continues and reports what it
    could not do, which is recoverable, rather than stopping on the first
    hiccup, which is not.
    """
    try:
        return _run_cell_inner(job)
    except BaseException as exc:  # noqa: BLE001 -- deliberately total
        task_id, model_name = job[0], job[1]
        return [{"_failed": f"{task_id}/{model_name}: {type(exc).__name__}: {exc}"[:300]}]


def _run_cell_inner(job: tuple) -> list[dict]:
    task_id, model_name, arm_keys, turn0_program, turn0_tokens = job
    task = _WORKER["tasks"][task_id]
    model = _WORKER["models"][model_name]
    loop = _WORKER["loop"]

    if turn0_program:
        from repairloop.loop.model import Completion

        turn0 = turn0_program
        completion = Completion(text=turn0, prompt_tokens=0, completion_tokens=turn0_tokens)
    else:
        turn0, completion = loop.initial_program(task, model)

    out = []
    arm_keys = list(arm_keys)
    if _WORKER.get("shuffle_arm_order"):
        # Arms otherwise run in registry order within a cell (N, EXEC-F,
        # EXEC-G, ...). Randomising the order per cell, under a seed derived
        # from the cell, lets a paired contrast be checked for an order effect.
        random.Random(f"armorder:{_WORKER.get('sample_seed', 0)}:{task_id}:{model_name}").shuffle(arm_keys)
    for position, key in enumerate(arm_keys):
        arm_key, _, wording = key.partition("@")
        if wording:
            # A wording condition: the arm is run with this post-green wording and
            # recorded under the suffixed key so conditions pair within the cell.
            loop.post_green_wording = wording
        traj = loop.run(task, model, ARMS_BY_KEY[arm_key],
                        turn0_program=turn0, turn0_completion=completion)
        rec = traj.to_record()
        if wording:
            rec["arm"] = key
            rec["key"] = f"{task.substrate}::{task.task_id}::{model.name}::{key}"
            rec["post_green_wording"] = wording
        rec["arm_order_position"] = position
        rec["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        for turn_rec in rec["turns"]:
            measured = turn_rec["program"] + "\n" if _WORKER.get("newline_fix") else turn_rec["program"]
            report, _l, _s = measure_cached(measured, CACHE)
            turn_rec["quality"] = report.to_dict()
        out.append(rec)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, help="JSON config with models and substrates")
    ap.add_argument("--dry-run", action="store_true", help="stub model, no API calls, no cost")
    ap.add_argument("--tasks", type=int, default=None,
                    help="sample this many tasks per substrate (seeded random, NOT the first N)")
    ap.add_argument("--sample-seed", type=int, default=20260817,
                    help="seed for task sampling; fixed so the sample is reproducible")
    ap.add_argument("--substrate", action="append", dest="substrates",
                    choices=sorted(SUBSTRATES), help="repeatable; default all in config")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--budget-tokens", type=int, default=None,
                    help="hard ceiling on total tokens; the run stops cleanly when "
                         "reached. REQUIRED for any run that spends money")
    ap.add_argument("--no-budget", action="store_true",
                    help="explicitly run without a ceiling (must be stated, never implied)")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel workers over (task, model) cells; the parent "
                    "remains the sole writer to the run store")
    ap.add_argument("--strata", default="analysable",
                    help="comma-separated turn-0 strata to run when --from-prescreen "
                    "is given; 'analysable' means everything except saturated. Use "
                    "e.g. 'repairable,signal_only' to target cells that HAVE a visible "
                    "failure, which are the only ones where a gate can fire")
    ap.add_argument("--from-prescreen", type=Path, default=None,
                    help="prescreen run log; run arms ONLY on (task, model) cells whose "
                    "turn-0 stratum can carry signal, and reuse the screened turn-0 "
                    "program so it is not paid for twice")
    ap.add_argument("--arms", default=None,
                    help="comma-separated arm keys to run (default: all five). "
                    "For PROBE runs only: a run that omits arms cannot feed the "
                    "pre-registered contrasts and must use its own run id")
    ap.add_argument("--control-wording", default="v1",
                    choices=sorted(CONTROL_WORDINGS),
                    help="which control-prompt wording the N arm uses. Anything "
                    "other than v1 is the control-wording robustness probe and "
                    "must use its own run id; recorded in the manifest")
    ap.add_argument("--post-green-wording", default="v1",
                    choices=sorted(POST_GREEN_WORDINGS),
                    help="which sentence follows a clean report in the feedback "
                    "arms. Anything other than v1 is the post-green wording probe "
                    "and must use its own run id; recorded in the manifest")
    ap.add_argument("--post-green-wordings", default=None,
                    help="comma list of POST_GREEN_WORDINGS to run as SEPARATE conditions of "
                    "each selected arm inside one cell (e.g. v1,v2), so the conditions share "
                    "the cell's turn 0 and, with --shuffle-arm-order, run in randomized "
                    "order within the cell. Records carry arm keys like EXEC-F@v2. Probe "
                    "setting, recorded in the manifest")
    ap.add_argument("--newline-fix", action="store_true",
                    help="analyse programs with a trailing newline so the static "
                    "block carries no extractor-introduced finding (harness "
                    "correction; probe setting, recorded in the manifest)")
    ap.add_argument("--aligned-feedback", action="store_true",
                    help="after a gate rejection, build the execution block from "
                    "the restored program's grading rather than the rejected "
                    "candidate's (harness correction; probe setting)")
    ap.add_argument("--shuffle-arm-order", action="store_true",
                    help="randomise the order in which a cell's arms run, seeded "
                    "per cell (probe setting, recorded in the manifest)")
    args = ap.parse_args()

    # Keys come from .env (gitignored) unless already exported.
    loaded = load_dotenv()
    if loaded:
        print(f"loaded {len(loaded)} key(s) from .env: {', '.join(sorted(loaded))}")

    config = json.loads(args.config.read_text()) if args.config else {}
    if not args.dry_run and not config.get("models"):
        ap.error("a --config with models is required unless --dry-run is given")

    models = build_models(config, args.dry_run)
    if not args.dry_run:
        # Fail before spending on the models whose keys ARE present.
        require(*{m.api_key_env for m in models if hasattr(m, "api_key_env")})
    substrate_names = args.substrates or config.get("substrates") or ["humanevalplus"]
    run_id = args.run_id or ("dry-run" if args.dry_run else config.get("run_id", "run"))

    # Probe options change what a trajectory means, so a probe must not share a
    # store with the main experiment: mixing wordings or partial arm sets under
    # one run id would be a silent confound discoverable only by rereading
    # manifests. Probes therefore require an explicit run id, and a store whose
    # manifest records different probe settings refuses to accept more records.
    if args.arms:
        unknown = [k for k in args.arms.split(",") if k not in ARMS_BY_KEY]
        if unknown:
            ap.error(f"--arms: unknown arm key(s) {unknown}; valid: {sorted(ARMS_BY_KEY)}")
    active_arms = (tuple(a for a in ARMS if a.key in set(args.arms.split(",")))
                   if args.arms else ARMS)
    harness = {"newline_fix": args.newline_fix, "aligned_feedback": args.aligned_feedback,
               "shuffle_arm_order": args.shuffle_arm_order,
               "post_green_wordings": (sorted(args.post_green_wordings.split(","))
                                       if args.post_green_wordings else None)}
    if args.post_green_wordings:
        bad = [w for w in args.post_green_wordings.split(",") if w not in POST_GREEN_WORDINGS]
        if bad:
            ap.error(f"--post-green-wordings: unknown {bad}; valid: {sorted(POST_GREEN_WORDINGS)}")
    is_probe = (args.arms is not None or args.control_wording != "v1"
                or args.post_green_wording != "v1" or any(harness.values()))
    if is_probe and not args.run_id:
        raise SystemExit("--arms / --control-wording / --post-green-wording / harness "
                         "corrections define a probe run: pass an explicit --run-id for it.")
    manifest_path = ROOT / "runs" / f"{run_id}.manifest.json"
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text())
        prior_wording = prior.get("control_wording", "v1")
        prior_green = prior.get("post_green_wording", "v1")
        prior_arms = prior.get("arms", [a.key for a in ARMS])
        prior_harness = prior.get("harness", {k: False for k in harness})
        prior_harness.setdefault("post_green_wordings", None)
        if (prior_wording != args.control_wording
                or prior_green != args.post_green_wording
                or set(prior_arms) != {a.key for a in active_arms}
                or prior_harness != harness):
            raise SystemExit(
                f"run '{run_id}' was recorded with arms={prior_arms}, "
                f"control_wording={prior_wording}, post_green_wording={prior_green}, "
                f"harness={prior_harness}; this invocation asks for "
                f"arms={[a.key for a in active_arms]}, control_wording="
                f"{args.control_wording}, post_green_wording={args.post_green_wording}, "
                f"harness={harness}. Refusing to mix them in one store."
            )
    store = RunStore(ROOT / "runs", run_id)
    # The module docstring has always said a paid run "refuses to start without
    # an explicit budget ceiling". It did not: --budget-tokens defaulted to None,
    # which BudgetGuard treats as no ceiling, and there was no --budget-usd flag
    # at all. That gap is why a mis-specified filter was able to start the full
    # grid with nothing to stop it. Spending now requires either a ceiling or an
    # explicit statement that you want none.
    if not args.dry_run and args.budget_tokens is None and not args.no_budget:
        raise SystemExit(
            "refusing to start a paid run with no budget ceiling.\n"
            "  pass --budget-tokens N (recommended), or --no-budget to opt out,\n"
            "  or --dry-run to exercise the pipeline without spending."
        )
    carried = recorded_spend(store)
    budget = BudgetGuard(args.budget_tokens, already_spent=carried)
    if carried:
        print(f"resuming: {carried:,} tokens already charged to this run"
              + (f" of {args.budget_tokens:,}" if args.budget_tokens else ""),
              flush=True)

    store.write_manifest({
        "run_id": run_id,
        "dry_run": args.dry_run,
        "horizon": args.horizon,
        "arms": [a.key for a in active_arms],
        "control_wording": args.control_wording,
        "post_green_wording": args.post_green_wording,
        "harness": harness,
        "models": [m.describe() for m in models],
        "substrates": substrate_names,
        "task_limit": args.tasks,
        "sample_seed": args.sample_seed,
        "budget_tokens": args.budget_tokens,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        # Which environment produced this run. The static analysers decide what
        # the ALL-* arms are shown and the grading interpreter decides pass/fail,
        # so a trajectory is not interpretable without them.
        "environment": capture_env(
            grading_python=grading_python(),
            split_manifests={
                name: hashlib.sha256(
                    (ROOT / "data" / "splits" / f"{name}.json").read_bytes()
                ).hexdigest()[:16]
                for name in substrate_names
                if (ROOT / "data" / "splits" / f"{name}.json").exists()
            },
        ),
    })

    loop = RepairLoop(grade_side=grade_side, analyse=analyse, horizon=args.horizon,
                      control_wording=args.control_wording,
                      post_green_wording=args.post_green_wording,
                      newline_fix=args.newline_fix, aligned_feedback=args.aligned_feedback)
    _WORKER["shuffle_arm_order"] = args.shuffle_arm_order
    _WORKER["sample_seed"] = args.sample_seed
    _WORKER["newline_fix"] = args.newline_fix
    done = store.completed_keys()
    n_new = 0
    n_failed = 0

    # Prescreen gating. Two effects, both material: cells whose endpoint cannot
    # move are skipped entirely, and the turn-0 program the screen already paid
    # for is reused rather than regenerated -- turn 0 is roughly a sixth of a
    # trajectory's tokens and is shared by all five arms.
    screened: dict[tuple[str, str], dict] = {}
    if args.from_prescreen:
        wanted = ({"repairable", "silent_wrong", "signal_only"}
                  if args.strata == "analysable"
                  else {s.strip() for s in args.strata.split(",")})

        # Resolve a bare run id against runs/, the way every other run id is
        # written. Then FAIL if it does not resolve or yields nothing.
        #
        # This used to be silent, and the silence was expensive: a bare
        # `--from-prescreen prescreen-final` resolved to ./prescreen-final.jsonl,
        # which does not exist, so the screen came back empty -- and an empty
        # screen means "no filter", so the run quietly began the entire
        # 3,289-cell grid instead of the 82 targeted cells. A narrowing flag
        # that silently widens to everything when it cannot find its input is
        # the wrong default in every case, and a paid one in this case.
        path = args.from_prescreen
        if path.parent == Path("."):
            path = ROOT / "runs" / path.name
        if path.suffix != ".jsonl":
            path = path.with_suffix(".jsonl")
        if not path.exists():
            raise SystemExit(f"--from-prescreen: no such run log: {path}")

        for rec in RunStore(path.parent, path.stem).read():
            if rec.get("stratum") in wanted:
                screened[(rec["task_id"], rec["model"])] = rec
        if not screened:
            raise SystemExit(
                f"--from-prescreen {path.name}: no cells in strata {sorted(wanted)}. "
                "Refusing to run: an empty screen would mean no filter at all."
            )
        print(f"prescreen: {len(screened)} cell(s) in strata {sorted(wanted)}", flush=True)

    for sub_name in substrate_names:
        substrate = SUBSTRATES[sub_name]()
        tasks = list(substrate.load())

        # A prescreen entry for a task the substrate no longer yields means the
        # task was excluded after the screen ran -- normally because a later
        # reference audit condemned it. Dropping it is right; dropping it
        # silently is not, since the screen's cell count would then disagree
        # with the run's for no visible reason.
        if screened:
            live = {t.task_id for t in tasks}
            stale = sorted({tid for tid, _ in screened if tid not in live})
            if stale:
                print(f"  {len(stale)} screened task(s) no longer in {sub_name} "
                      f"(excluded after the screen): {stale[:6]}"
                      f"{' ...' if len(stale) > 6 else ''}", flush=True)

        if args.tasks and args.tasks < len(tasks):
            rng = random.Random(f"{args.sample_seed}:{sub_name}")
            tasks = sorted(rng.sample(tasks, args.tasks), key=lambda t: t.task_id)

        # Build the job list first: one entry per (task, model) cell, carrying
        # the arms still outstanding and the screened turn-0 if we have it.
        #
        # The list is SHUFFLED under a fixed seed before running. Task ids are
        # not arbitrary -- BigCodeBench numbers them in domain order, so
        # consecutive ids share libraries and difficulty. Executing in id order
        # means any partial run is a contiguous slice of the benchmark rather
        # than a sample of it, and a long run WILL be partial sometimes: this
        # one already died once to an upstream rate limit at 210 trajectories,
        # and its completed tasks were numbered 6 to 74.
        #
        # Shuffling makes every prefix a valid random sample, so an interrupted
        # run still yields analysable data instead of a biased corner of the
        # substrate. The seed keeps it reproducible, and resume is unaffected
        # because completion is keyed by content, not by position.
        jobs = []
        for task in tasks:
            for model in models:
                if screened and (task.task_id, model.name) not in screened:
                    continue
                condition_keys = ([f"{a.key}@{w}" for a in active_arms
                                   for w in args.post_green_wordings.split(",")]
                                  if args.post_green_wordings else [a.key for a in active_arms])
                pending = [k for k in condition_keys
                           if f"{task.substrate}::{task.task_id}::{model.name}::{k}" not in done]
                if not pending:
                    continue
                cached = screened.get((task.task_id, model.name)) or {}
                jobs.append((task.task_id, model.name, pending,
                             cached.get("turn0_program"), cached.get("tokens", 0)))

        print(f"\n=== {sub_name}: {len(jobs)} cell(s) to run, "
              f"{len(models)} model(s) x {len(active_arms)} arm(s) ===", flush=True)

        random.Random(f"joborder:{args.sample_seed}:{sub_name}").shuffle(jobs)

        if args.workers > 1 and jobs:
            import multiprocessing as mp

            ctx = mp.get_context("spawn")
            with ctx.Pool(args.workers, initializer=_init_worker,
                          initargs=(config, args.horizon, sub_name,
                                    args.control_wording,
                                    args.post_green_wording,
                                    args.newline_fix, args.aligned_feedback,
                                    args.shuffle_arm_order, args.sample_seed)) as pool:
                for i, recs in enumerate(pool.imap_unordered(_run_cell, jobs), 1):
                    # Turn 0 is generated ONCE per cell and appears in every
                    # arm's record, so summing per-arm totals would count it
                    # five times. The serial path already avoids this; matching
                    # it here keeps the budget guard meaning the same thing on
                    # both paths.
                    if recs and "_failed" in recs[0]:
                        n_failed += 1
                        print(f"  cell skipped -- {recs[0]['_failed']}", flush=True)
                        continue
                    if recs:
                        t0 = recs[0]["turns"][0]
                        turn0_tokens = t0["prompt_tokens"] + t0["completion_tokens"]
                        budget.add(sum(r["total_tokens"] for r in recs)
                                   - (len(recs) - 1) * turn0_tokens)
                    for rec in recs:
                        store.append(rec)
                        n_new += 1
                    if i % 10 == 0 or i == len(jobs):
                        print(f"  [{i}/{len(jobs)} cells] {n_new} trajectories, "
                              f"{budget.spent:,} tokens", flush=True)
                    if budget.exhausted:
                        print("  budget ceiling reached -- stopping cleanly", flush=True)
                        pool.terminate()
                        break
        else:
            for task in tasks:
                for model in models:
                    if budget.exhausted:
                        print("  budget ceiling reached -- stopping cleanly", flush=True)
                        break
                    if screened and (task.task_id, model.name) not in screened:
                        continue
                    pending = [a for a in active_arms
                               if f"{task.substrate}::{task.task_id}::{model.name}::{a.key}" not in done]
                    if args.post_green_wordings:
                        raise SystemExit("--post-green-wordings requires --workers > 1 (pool path)")
                    if not pending:
                        continue
                    cached = screened.get((task.task_id, model.name))
                    if cached and cached.get("turn0_program"):
                        from repairloop.loop.model import Completion

                        turn0 = cached["turn0_program"]
                        completion = Completion(text=turn0, prompt_tokens=0,
                                                completion_tokens=cached.get("tokens", 0))
                    else:
                        turn0, completion = loop.initial_program(task, model)
                        budget.add(completion.total_tokens)

                    if args.shuffle_arm_order:
                        random.Random(f"armorder:{args.sample_seed}:{task.task_id}:{model.name}").shuffle(pending)
                    for position, arm in enumerate(pending):
                        traj = loop.run(task, model, arm,
                                        turn0_program=turn0, turn0_completion=completion)
                        rec = traj.to_record()
                        rec["arm_order_position"] = position
                        for turn_rec in rec["turns"]:
                            measured = turn_rec["program"] + "\n" if args.newline_fix else turn_rec["program"]
                            report, _l, _s = measure_cached(measured, CACHE)
                            turn_rec["quality"] = report.to_dict()
                        store.append(rec)
                        budget.add(rec["total_tokens"] - completion.total_tokens)
                        n_new += 1
                        print(f"  {task.task_id} {model.name} {arm.key}: "
                              f"hidden {rec['turns'][-1]['hidden']['n_passed']}"
                              f"/{rec['turns'][-1]['hidden']['n_passed'] + rec['turns'][-1]['hidden']['n_failed']}"
                              f" overfit_events={rec['n_overfit_events']}", flush=True)

    total = sum(r.get("total_tokens", 0) for r in store.read())
    print(f"\n{n_new} new trajectory(ies); {len(store.completed_keys())} total in store")
    if n_failed:
        # Say it loudly. A skipped cell is simply absent from the run log, which
        # is indistinguishable from a cell that was never scheduled -- so a
        # silent count here would let a partially-failed run read as complete.
        print(f"!! {n_failed} cell(s) could not be run and are ABSENT from the "
              f"results.\n"
              f"   They are not a random sample: a cell fails when its provider "
              f"is unavailable,\n"
              f"   which correlates with model. Re-run to fill them in, and "
              f"report any that persist.")
    print(f"tokens this store: {total:,}")
    problems = store.verify()
    print("store integrity:", "OK" if not problems else problems[:3])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
