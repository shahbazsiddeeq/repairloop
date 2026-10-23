#!/usr/bin/env python3
"""Primary analysis: the four pre-registered contrasts.

The hypothesis set is fixed in `repairloop.loop.arms.PLANNED_CONTRASTS`, in the
package rather than here, so it cannot drift once results are visible. Each
contrast varies exactly ONE factor -- that is asserted, not assumed.

Primary endpoint: hidden-test correctness of the DEPLOYED program at the final
turn (the last accepted one, since a gated arm rolls back), intent-to-treat over
every screened cell. Paired by task, because all five arms branch from the same
turn-0 program, which is what makes an arm difference attributable to the arm.

INFERENCE. p-values come from a cluster sign-flip permutation test; confidence
intervals from a paired cluster bootstrap. The two are not interchangeable and
using the bootstrap for both was wrong here. Under the sharp null, arm labels
are exchangeable within a (substrate, task, model) cell, so flipping the sign of
each cluster's summed difference generates the exact null. The percentile
bootstrap is well calibrated for the CI, but its tail is the chance of drawing
none of the k discordant clusters, about exp(-k), where the exact paired tail is
2^-k. With the gate firing on a few percent of turns, k is single-digit and the
two disagree by (e/2)^k -- at k=5 that is p=0.013 versus p=0.063, the difference
between a starred result and nothing. The gate contrast lives exactly in that
regime, so the permutation test is the primary inference.

There is deliberately NO mixed-effects model. An earlier version of this
docstring claimed one with a bootstrap fallback; none was ever implemented, and
a methods claim the artifact contradicts in one grep is worse than a simpler
method honestly described. The paired design already absorbs task and model
effects by differencing, which is what a random intercept would have bought.

OVERFITTING IS REPORTED AS A CHANGE, NOT A LEVEL. The visible and hidden suites
are not equivalent instruments -- for BigCodeBench the hidden half is never
smaller, and the turn-0 gap is measurably non-zero -- so a raw final gap
confounds overfitting with a fixed suite-difficulty offset. Because all arms
branch from ONE shared turn-0 program, that offset is identical within a cell
and cancels exactly in `delta_gap = gap_final - gap_turn0`. Levels are printed
for description; contrasts use the change.

    python scripts/analyse.py --run main
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repairloop.analysis.outcomes import (  # noqa: E402
    divergence_series,
    eligibility_stratum,
    outcome,
)
from repairloop.loop.arms import ARMS_BY_KEY, PLANNED_CONTRASTS  # noqa: E402
from repairloop.store.checkpoint import RunStore  # noqa: E402

#: Cluster for both the permutation test and the bootstrap. Task alone is not
#: enough: BigCodeBench-Hard's ids are a strict subset of Full's, so two
#: substrates in one run share id strings and would silently collapse together.
CLUSTER = ["substrate", "task_id"]


def load(run: str) -> pd.DataFrame:
    """Read a run through the store, which refuses a damaged log.

    Hand-parsing the JSONL and skipping every decode error -- as this did --
    defeats the store's corruption guard: a torn FINAL line is expected after an
    interrupt, but a bad line mid-file means real damage, and silently dropping
    it yields a quietly incomplete analysis.
    """
    rows = []
    for rec in RunStore(ROOT / "runs", run).read(strict=True):
        o = outcome(rec)
        div = divergence_series(rec)
        accepted = [d for d in div if d["accepted"]]
        deployed, initial = accepted[-1], div[0]
        rows.append({
            "task_id": o.task_id, "model": o.model, "arm": o.arm,
            "substrate": o.substrate,
            "hidden_all_passed": int(o.hidden_all_passed),
            # Joint success: the deployed program passes every visible AND every
            # hidden test. Hidden-only success can include a program that fails
            # a visible test it was shown; the joint measure cannot.
            "joint_all_passed": int(o.hidden_all_passed and o.visible_passed == o.visible_total),
            "hidden_rate": o.hidden_passed / max(o.hidden_total, 1),
            "hidden_rate_turn0": o.hidden_passed_turn0 / max(o.hidden_total, 1),
            "visible_rate": o.visible_passed / max(o.visible_total, 1),
            # The DEPLOYED program's gap. Reading div[-1] took the last
            # candidate, which in a gated arm is often one the gate threw away,
            # so the row reported a gap for one program beside pass rates from
            # another -- an error that by construction only touched gated arms.
            "final_gap": deployed["gap"],
            "gap_turn0": initial["gap"],
            "delta_gap": deployed["gap"] - initial["gap"],
            "final_turn": deployed["turn"],
            "n_rejected": o.n_rejected,
            # Deployed-view by default: comparable across arms. The all-candidate
            # count is kept beside it for the model-behaviour view.
            "n_overfit": o.n_overfit_events_deployed,
            "n_overfit_any": o.n_overfit_events,
            "visible_total": o.visible_total,
            "tokens": o.total_tokens,
            "stratum": eligibility_stratum(rec),
            "net_regression": int(o.net_regression),
        })
    df = pd.DataFrame(rows)
    dup = df.duplicated(CLUSTER + ["model", "arm"])
    if dup.any():
        raise SystemExit(f"{int(dup.sum())} duplicate (substrate, task, model, arm) rows -- "
                         "the pairing would silently drop data")
    return df


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down, order preserved."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def _paired(df: pd.DataFrame, a: str, b: str, col: str):
    """Rows where both arms ran, aligned, with their cluster labels."""
    wide = df.pivot_table(index=CLUSTER + ["model"], columns="arm",
                          values=col, aggfunc="first")
    if a not in wide.columns or b not in wide.columns:
        return None, None, 0
    both = wide[[a, b]]
    pairs = both.dropna()
    dropped = len(both) - len(pairs)
    if pairs.empty:
        return None, None, dropped
    diff = (pairs[a] - pairs[b]).to_numpy(dtype=float)
    clusters = pd.MultiIndex.from_arrays(
        [pairs.index.get_level_values(i) for i in range(len(CLUSTER))]
    ).to_numpy()
    return diff, clusters, dropped


def sign_flip_p(diff: np.ndarray, clusters: np.ndarray,
                n_perm: int = 20_000, seed: int = 0) -> float:
    """Exact-in-distribution cluster sign-flip permutation test.

    Under the sharp null of no arm effect the two arms' labels are exchangeable
    within a cell, so negating a whole cluster's contribution is a valid
    relabelling. Flipping CLUSTERS rather than rows preserves within-task
    dependence, the same reason the bootstrap resamples tasks.
    """
    uniq, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=diff, minlength=len(uniq))
    n = len(diff)
    obs = diff.sum() / n
    rng = np.random.default_rng(seed)
    flips = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(uniq)))
    null = (flips @ sums) / n
    # (B + 1) correction: a permutation p-value is never exactly zero, and
    # printing p = 0.000 is not reportable.
    return float((1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (n_perm + 1))


def cluster_bootstrap_ci(diff: np.ndarray, clusters: np.ndarray,
                         n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """Percentile CI, resampling whole clusters so pairing is preserved."""
    uniq, inv = np.unique(clusters, return_inverse=True)
    groups = [diff[inv == i] for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        boots[i] = np.concatenate([groups[j] for j in pick]).mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def contrast(df: pd.DataFrame, a: str, b: str, col: str) -> dict:
    diff, clusters, dropped = _paired(df, a, b, col)
    if diff is None:
        return {"n_pairs": 0, "n_dropped": dropped}
    lo, hi = cluster_bootstrap_ci(diff, clusters)
    n_disc = int(np.sum(diff != 0))
    return {
        "n_pairs": int(len(diff)),
        "n_clusters": int(len(np.unique(clusters))),
        # The quantity that actually drives power. Reporting only n_pairs makes
        # a contrast look far better supported than it is when nearly every
        # pair is a tie, which is the norm for the gate contrasts.
        "n_discordant": n_disc,
        "n_dropped": dropped,
        "estimate": float(diff.mean()),
        "ci_low": lo, "ci_high": hi,
        "p": sign_flip_p(diff, clusters),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="main")
    ap.add_argument("--endpoint", default="hidden_all_passed",
                    choices=["hidden_all_passed", "joint_all_passed", "hidden_rate", "delta_gap"])
    ap.add_argument("--strata", default="repairable",
                    choices=["all", "analysable", "repairable", "by-stratum"],
                    help="turn-0 strata to include; stated with every estimate")
    ap.add_argument("--min-visible", type=int, default=0,
                    help="drop cells with fewer than this many visible tests")
    ap.add_argument("--by-model", action="store_true",
                    help="also report every contrast within each model")
    ap.add_argument("--substrate", default=None,
                    help="restrict to one substrate of a multi-substrate run (e.g. humanevalplus); "
                         "the output file name carries the substrate")
    args = ap.parse_args()

    df = load(args.run)
    if args.substrate:
        df = df[df.substrate == args.substrate]
    if df.empty:
        print("no trajectories")
        return 1

    if args.min_visible:
        df = df[df.visible_total >= args.min_visible]

    strata_sets = {
        "all": [("all", df)],
        "analysable": [("analysable", df[df.stratum != "saturated"])],
        "repairable": [("repairable", df[df.stratum == "repairable"])],
        # These strata answer different questions and move in opposite
        # directions: signal_only cells start with hidden fully passing, so the
        # endpoint can only fall, while repairable cells can only rise. Pooling
        # them yields a mixture whose weights are an artifact of the screen.
        "by-stratum": [(s, g) for s, g in df.groupby("stratum") if s != "saturated"],
    }[args.strata]

    print(f"ANALYSIS — run '{args.run}', endpoint '{args.endpoint}'")
    print("=" * 78)
    print(f"{len(df)} trajectories | {df.task_id.nunique()} tasks | "
          f"{df.model.nunique()} models | {df.substrate.nunique()} substrate(s)")
    print("p: cluster sign-flip permutation test.  CI: paired cluster bootstrap.\n")

    # Model is CROSSED with task, not nested, and the pooled estimate averages
    # over three models with very different noise floors -- one frontier model
    # with no temperature control and two near-deterministic open-weight ones.
    # The pooled number is not wrong, but "does gating help weaker models more?"
    # is the obvious question and pooling cannot answer it. Note also that the
    # generalisation claim rests on n=3 models, not on the cell count.
    if args.by_model:
        strata_sets = [(f"{lab} / {m}", g)
                       for lab, sub in strata_sets
                       for m, g in sorted(sub.groupby("model"))] + strata_sets

    all_results = []
    for label, sub in strata_sets:
        if sub.empty:
            continue
        print(f"--- stratum: {label}  (n={len(sub)}) ---")
        print("Per-arm marginals")
        for arm, g in sub.groupby("arm"):
            print(f"  {arm:8s} n={len(g):4d}  {args.endpoint}={g[args.endpoint].mean():+.3f}  "
                  f"gap0={g.gap_turn0.mean():+.3f} gapK={g.final_gap.mean():+.3f} "
                  f"Dgap={g.delta_gap.mean():+.3f}  rejects={int(g.n_rejected.sum()):4d}  "
                  f"overfit={int(g.n_overfit.sum()):3d}(deployed)/"
                  f"{int(g.n_overfit_any.sum()):3d}(any)")

        results, praw = [], []
        for a, b, question in PLANNED_CONTRASTS:
            ca, cb = ARMS_BY_KEY[a], ARMS_BY_KEY[b]
            varied = (ca.channel != cb.channel) + (ca.policy != cb.policy)
            assert varied == 1, f"{a} vs {b} varies {varied} factors -- not interpretable"
            r = contrast(sub, a, b, args.endpoint)
            results.append((a, b, question, r))
            praw.append(r.get("p", 1.0))

        # Holm over the contrasts that actually ran; correcting for tests that
        # were never performed inflates the multipliers on the ones that were.
        live = [i for i, (_, _, _, r) in enumerate(results) if r.get("n_pairs")]
        adj = dict(zip(live, holm([praw[i] for i in live])))

        print("\nPre-registered contrasts (paired; Holm-corrected within stratum)")
        for i, (a, b, q, r) in enumerate(results):
            if not r.get("n_pairs"):
                print(f"  {a:7s} - {b:7s}  no paired data")
                continue
            padj = adj[i]
            star = "*" if padj < 0.05 else " "
            print(f"  {a:7s} - {b:7s}  d={r['estimate']:+.3f} "
                  f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  "
                  f"p={r['p']:.4f} holm={padj:.4f}{star}")
            print(f"            n={r['n_pairs']} pairs / {r['n_clusters']} clusters / "
                  f"{r['n_discordant']} discordant"
                  + (f" / {r['n_dropped']} dropped" if r["n_dropped"] else ""))
            # Power lives on the DISCORDANT-pair scale, not the cell scale. A
            # contrast with 4,000 pairs and 3 discordant ones cannot reach
            # significance whatever the effect: the smallest attainable
            # two-sided p is 2^-k. Saying so beside the estimate stops a wide
            # CI and a null p-value from reading as evidence of no effect.
            floor = 2.0 ** -max(r["n_discordant"], 1)
            if r["n_discordant"] < 6:
                print(f"            UNDERPOWERED: with {r['n_discordant']} discordant "
                      f"pair(s) the smallest attainable p is {min(1.0, 2*floor):.3f}; "
                      f"read the interval, not the p-value")
            print(f"            {q}")
            all_results.append({"stratum": label, "a": a, "b": b, "question": q,
                                "holm": padj,
                                "min_attainable_p": min(1.0, 2 ** (1 - max(r["n_discordant"], 1))),
                                **r})
        print()

    # How complete was the run this describes? An analysis of a partial run is
    # a legitimate thing to produce and a dangerous thing to find later with no
    # label on it -- the file name says 'main' either way. Recording coverage
    # against the screen makes a mid-run analysis self-identifying.
    coverage = {}
    screen = ROOT / "runs" / "prescreen-final.jsonl"
    if screen.exists():
        import collections as _c

        # Count only screened cells whose task is STILL in the frozen split.
        # BigCodeBench/590 was excluded after the screen ran, so counting the
        # screen verbatim set an unreachable target and the report said
        # "PARTIAL" while showing 100% for every model -- a contradiction that
        # would train a reader to ignore the flag.
        live = set()
        split = ROOT / "data" / "splits" / f"{df.substrate.iloc[0]}.json"
        if split.exists():
            live = {t["task_id"] if isinstance(t, dict) else t
                    for t in json.loads(split.read_text())["tasks"]}
        target = _c.Counter()
        for line in screen.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("stratum") != "saturated" and (not live or rec["task_id"] in live):
                    target[rec["model"]] += 1
        got = df.groupby("model").task_id.nunique().to_dict()
        coverage = {
            m: {"cells": int(got.get(m, 0)), "target": int(n),
                "fraction": round(got.get(m, 0) / n, 4) if n else None}
            for m, n in sorted(target.items())
        }
        coverage["_complete"] = all(
            v["cells"] >= v["target"] for v in coverage.values() if isinstance(v, dict))
        if not coverage["_complete"]:
            print("\n  NOTE: this analysis covers a PARTIAL run "
                  + ", ".join(f"{m} {v['fraction']:.0%}"
                              for m, v in coverage.items() if isinstance(v, dict)))

    tag = f"{args.run}-{args.substrate}" if args.substrate else args.run
    out = ROOT / "data" / "audit" / f"analysis_{tag}_{args.endpoint}_{args.strata}.json"
    out.write_text(json.dumps({
        "run": args.run, "endpoint": args.endpoint, "strata": args.strata,
        "min_visible": args.min_visible,
        "coverage": coverage,
        "inference": {"p": "cluster sign-flip permutation, 20000 draws",
                      "ci": "paired cluster bootstrap, 10000 draws",
                      "cluster": CLUSTER},
        "n_trajectories": len(df),
        "contrasts": all_results,
    }, indent=2, default=float))
    print(f"written: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
