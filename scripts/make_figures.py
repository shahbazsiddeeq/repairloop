#!/usr/bin/env python3
"""Generate the paper's result figures from a run log.

Driven entirely by recorded data -- there is no mock path and no hand-entered
number, so a figure cannot drift from the run it claims to describe. The
illustrative figures used for the planning deck are separate and live in
Paper/generators; nothing here can be mistaken for them because everything here
carries the run id and the trajectory count it was built from.

    python scripts/make_figures.py --run main

Panels:
  A  primary endpoint by arm, with paired bootstrap intervals
  B  visible and hidden pass rate by turn -- where the two diverge IS the effect
  C  the four pre-registered contrasts as a forest plot
  D  gate activity: how often the gate actually fired, and on what

Colours are the Okabe-Ito colourblind-safe set, assigned in a FIXED order by arm
so an arm keeps its colour across every figure and across a filter that drops
arms. EXEC-* are blues and ALL-* are oranges, with the gated member darker, so
the factorial's structure is legible before the legend is read.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Helvetica Neue", "Arial", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True})
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyse import CLUSTER, cluster_bootstrap_ci, contrast, load  # noqa: E402
from repairloop.analysis.outcomes import divergence_series  # noqa: E402
from repairloop.loop.arms import ARMS, PLANNED_CONTRASTS  # noqa: E402
from repairloop.store.checkpoint import RunStore  # noqa: E402

#: Fixed arm -> colour. Never cycled, never reassigned by rank: a filter that
#: drops an arm must not repaint the survivors.
ARM_COLOUR = {
    "N": "#000000",        # control: neutral, and visually outside the factorial
    "EXEC-F": "#56B4E9",   # sky blue
    "EXEC-G": "#0072B2",   # blue        (gated = darker member of the pair)
    "ALL-F": "#E69F00",    # orange
    "ALL-G": "#D55E00",    # vermillion  (gated = darker member of the pair)
}
ARM_ORDER = [a.key for a in ARMS]

INK = "#1a1a1a"
MUTED = "#6b6b6b"
GRID = "#d9d9d9"


def _style(ax) -> None:
    """Recessive axes: the marks carry the information, not the furniture."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=3)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def panel_endpoint(ax, df, endpoint: str) -> None:
    arms = [a for a in ARM_ORDER if a in set(df.arm)]
    means, los, his = [], [], []
    for arm in arms:
        vals = df[df.arm == arm][endpoint].to_numpy(dtype=float)
        clusters = df[df.arm == arm][CLUSTER[1]].to_numpy()
        means.append(vals.mean())
        if len(np.unique(clusters)) > 1:
            lo, hi = cluster_bootstrap_ci(vals - vals.mean(), clusters, n_boot=2000)
            los.append(-lo)
            his.append(hi)
        else:
            los.append(0.0)
            his.append(0.0)

    x = np.arange(len(arms))
    ax.bar(x, means, width=0.62, color=[ARM_COLOUR[a] for a in arms], zorder=3)
    ax.errorbar(x, means, yerr=[los, his], fmt="none", ecolor=INK,
                elinewidth=1.2, capsize=3, zorder=4)
    for xi, m in zip(x, means):
        ax.text(xi, m, f"{m:.2f}", ha="center", va="bottom", fontsize=9,
                color=INK, zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels(arms, fontsize=9, color=INK)
    ax.set_ylabel(endpoint.replace("_", " "), fontsize=9, color=INK)
    ax.set_title("A  Deployed-program correctness on held-out tests",
                 fontsize=10, color=INK, loc="left", pad=8)
    _style(ax)


def panel_divergence(ax, records) -> None:
    """Visible vs hidden by turn. The widening between them is the finding."""
    by_arm: dict[str, list[list[tuple[float, float]]]] = {}
    for rec in records:
        series = divergence_series(rec)
        by_arm.setdefault(rec["arm"], []).append(
            [(d["visible_rate"], d["hidden_rate"]) for d in series])

    for arm in ARM_ORDER:
        runs = by_arm.get(arm)
        if not runs:
            continue
        n_turns = min(len(r) for r in runs)
        vis = [float(np.mean([r[t][0] for r in runs])) for t in range(n_turns)]
        hid = [float(np.mean([r[t][1] for r in runs])) for t in range(n_turns)]
        turns = range(n_turns)
        ax.plot(turns, vis, color=ARM_COLOUR[arm], linewidth=2, zorder=3)
        ax.plot(turns, hid, color=ARM_COLOUR[arm], linewidth=2, zorder=3,
                linestyle=(0, (3, 2)))
        ax.fill_between(turns, hid, vis, color=ARM_COLOUR[arm], alpha=0.10, zorder=2)

    ax.set_xlabel("turn", fontsize=9, color=INK)
    ax.set_ylabel("pass rate", fontsize=9, color=INK)
    ax.set_title("B  Visible (solid) vs held-out (dashed); shaded area is the gap",
                 fontsize=10, color=INK, loc="left", pad=8)
    _style(ax)


def panel_contrasts(ax, df, endpoint: str) -> None:
    rows = []
    for a, b, question in PLANNED_CONTRASTS:
        r = contrast(df, a, b, endpoint)
        if r.get("n_pairs"):
            rows.append((f"{a} - {b}", r, question))
    if not rows:
        ax.text(0.5, 0.5, "no paired data", ha="center", va="center", color=MUTED)
        ax.axis("off")
        return

    y = np.arange(len(rows))[::-1]
    for yi, (label, r, _q) in zip(y, rows):
        colour = ARM_COLOUR.get(label.split(" - ")[0], INK)
        ax.plot([r["ci_low"], r["ci_high"]], [yi, yi], color=colour,
                linewidth=2.2, solid_capstyle="round", zorder=3)
        ax.plot([r["estimate"]], [yi], "o", color=colour, markersize=7,
                markeredgecolor="white", markeredgewidth=1.2, zorder=4)
        # Discordant-pair count decides whether the interval means anything;
        # printing it beside each row keeps a wide CI from reading as a null.
        ax.text(r["ci_high"], yi + 0.24, f"  k={r['n_discordant']}",
                fontsize=8, color=MUTED, va="center")

    ax.axvline(0, color=MUTED, linewidth=1, linestyle=":", zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9, color=INK)
    ax.set_xlabel("paired difference (95% cluster bootstrap)", fontsize=9, color=INK)
    ax.set_title("C  Pre-registered contrasts", fontsize=10, color=INK,
                 loc="left", pad=8)
    _style(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax.yaxis.grid(False)


def panel_gate(ax, df) -> None:
    gated = [a for a in ARM_ORDER if a.endswith("-G") and a in set(df.arm)]
    if not gated:
        ax.text(0.5, 0.5, "no gated arms in this run", ha="center", va="center",
                color=MUTED)
        ax.axis("off")
        return
    counts = [int(df[df.arm == a].n_rejected.sum()) for a in gated]
    trajs = [int((df.arm == a).sum()) for a in gated]
    x = np.arange(len(gated))
    ax.bar(x, counts, width=0.5, color=[ARM_COLOUR[a] for a in gated], zorder=3)
    for xi, c, n in zip(x, counts, trajs):
        ax.text(xi, c, f"{c} over {n} traj.", ha="center", va="bottom",
                fontsize=9, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(gated, fontsize=9, color=INK)
    ax.set_ylabel("rejection events", fontsize=9, color=INK)
    ax.set_title("D  How often the gate actually fired", fontsize=10, color=INK,
                 loc="left", pad=8)
    _style(ax)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="main")
    ap.add_argument("--endpoint", default="hidden_all_passed")
    # Every stratum is plottable. silent_wrong in particular -- cells whose
    # visible tests already pass while held-out tests fail -- is where the
    # headline contrast reverses, so it needs its own figure, not a footnote.
    ap.add_argument("--strata", default="repairable",
                    choices=["all", "analysable", "repairable",
                             "silent_wrong", "signal_only"])
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "figures")
    ap.add_argument("--panels", default="abcd", choices=["abcd", "ab"],
                    help="'ab' renders only the endpoint and divergence panels")
    ap.add_argument("--paper", action="store_true",
                    help="typeset for the paper: no in-figure provenance title "
                         "(the caption carries it) and a tighter layout; the "
                         "provenance is still printed to stdout")
    ap.add_argument("--no-legend", action="store_true",
                    help="omit the arm legend (for the lower half of a two-figure "
                         "float that shares the upper half's legend)")
    args = ap.parse_args()

    df = load(args.run)
    if args.strata == "analysable":
        df = df[df.stratum != "saturated"]
    elif args.strata in ("repairable", "silent_wrong", "signal_only"):
        df = df[df.stratum == args.strata]
    if df.empty:
        print(f"no trajectories in stratum '{args.strata}'")
        return 1
    # Filter by (task, model, arm), not by task id alone. A task can sit in
    # different strata for different models, so a task-level filter mixed
    # other strata's trajectories into panel B: in silent_wrong the visible
    # curve started at 0.85 where the stratum's definition requires 1.0.
    keep = set(zip(df.task_id, df.model, df.arm))
    records = [r for r in RunStore(ROOT / "runs", args.run).read(strict=True)
               if (r["task_id"], r["model"], r["arm"]) in keep]

    # --panels ab drops the contrast forest and the gate bars: in the paper
    # both duplicate other elements exactly (the contrasts table and the RQ3
    # text), and a four-panel figure* costs half a page against the limit.
    if args.panels == "ab":
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.3 if args.paper else 4.1))
        fig.patch.set_facecolor("white")
        panel_endpoint(axes[0], df, args.endpoint)
        panel_divergence(axes[1], records)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
        fig.patch.set_facecolor("white")
        panel_endpoint(axes[0][0], df, args.endpoint)
        panel_divergence(axes[0][1], records)
        panel_contrasts(axes[1][0], df, args.endpoint)
        panel_gate(axes[1][1], df)

    handles = [plt.Line2D([], [], color=ARM_COLOUR[a], linewidth=3, label=a)
               for a in ARM_ORDER if a in set(df.arm)]
    if not args.no_legend:
        fig.legend(handles=handles, loc="lower center", ncol=len(handles),
                   frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.005))

    # Provenance in the figure itself: a plot that cannot say which run it came
    # from is one that can be quietly reused after the data changes. In paper
    # mode the caption carries it and the line is printed instead.
    provenance = (f"[run '{args.run}', stratum '{args.strata}', "
                  f"{len(df)} trajectories, {df.task_id.nunique()} tasks, "
                  f"{df.model.nunique()} models]")
    if args.paper:
        print(f"provenance {provenance}")
        bottom = 0.005 if args.no_legend else 0.035
        fig.tight_layout(rect=(0, bottom, 1, 1))
    else:
        fig.suptitle(
            f"Iterative repair: correctness against held-out tests    {provenance}",
            fontsize=11, color=INK, y=0.985)
        fig.tight_layout(rect=(0, 0.035, 1, 0.955))

    args.out.mkdir(parents=True, exist_ok=True)
    suffix = ("" if args.panels == "abcd" else f"_{args.panels}") + ("_paper" if args.paper else "")
    path = args.out / f"results_{args.run}_{args.strata}{suffix}.png"
    fig.savefig(path, dpi=300, facecolor="white")
    print(f"written: {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
