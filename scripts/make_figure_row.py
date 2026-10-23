#!/usr/bin/env python
"""The paper's results figure at print size: one row of four panels.

Panels: (A) repairable endpoint by arm, (B) repairable visible/hidden pass rate
by turn, (C) silent_wrong endpoint by arm, (D) silent_wrong pass rates by turn.
Drawn at the final width (7.16 in, IEEE two-column text width) so that every
label is set at the size it prints; bar labels carry three decimals so that
0.003 does not print as 0.00; the visible/hidden gap is shown by solid versus
dashed lines rather than fills. Data, colours and estimators are those of
make_figures.py (same run log, same cluster-bootstrap intervals).

    python scripts/make_figure_row.py --run main --out ../Paper/draft/figures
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
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from analyse import CLUSTER, cluster_bootstrap_ci, load  # noqa: E402
from make_figures import ARM_COLOUR, ARM_ORDER, GRID, INK, MUTED  # noqa: E402
from repairloop.analysis.outcomes import divergence_series  # noqa: E402
from repairloop.store.checkpoint import RunStore  # noqa: E402

FS = 7  # point size at print

# Grayscale encoding (--grayscale): fill level = channel (N black, EXEC dark, ALL light),
# hatch = gate, marker = arm in the per-turn panels; visible solid / hidden dashed as before.
GRAY_FILL = {"N": "#111111", "EXEC-F": "#5a5a5a", "EXEC-G": "#5a5a5a", "ALL-F": "#b4b4b4", "ALL-G": "#b4b4b4"}
GRAY_HATCH = {"N": "", "EXEC-F": "", "EXEC-G": "////", "ALL-F": "", "ALL-G": "////"}
GRAY_MARKER = {"N": "o", "EXEC-F": "s", "EXEC-G": "^", "ALL-F": "D", "ALL-G": "v"}
GRAY = False


def style(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=FS, length=2, pad=1.5)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5, alpha=0.7); ax.set_axisbelow(True)


def endpoint_panel(ax, df, title):
    arms = [a for a in ARM_ORDER if a in set(df.arm)]
    means, los, his = [], [], []
    for arm in arms:
        vals = df[df.arm == arm]["hidden_all_passed"].to_numpy(dtype=float)
        clusters = df[df.arm == arm][CLUSTER[1]].to_numpy()
        means.append(vals.mean())
        lo, hi = cluster_bootstrap_ci(vals - vals.mean(), clusters, n_boot=2000)
        los.append(-lo); his.append(hi)
    x = np.arange(len(arms))
    if GRAY:
        for xi, m, a in zip(x, means, arms):
            ax.bar([xi], [m], width=0.64, color=GRAY_FILL[a], hatch=GRAY_HATCH[a], edgecolor="white", linewidth=0.4, zorder=3)
    else:
        ax.bar(x, means, width=0.64, color=[ARM_COLOUR[a] for a in arms], zorder=3)
    ax.errorbar(x, means, yerr=[los, his], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=4)
    top = max(m + h for m, h in zip(means, his))
    for i, (xi, m, h) in enumerate(zip(x, means, his)):
        ax.text(xi, m + h + (0.02 + 0.09 * (i % 2)) * top, f"{m:.3f}", ha="center", va="bottom", fontsize=FS - 1, color=INK, zorder=5)
    ax.set_ylim(0, top * 1.34)
    ax.set_xlim(-0.6, len(arms) - 0.4)
    ax.set_xticks(x); ax.set_xticklabels(arms, fontsize=FS - 0.5, color=INK, rotation=30, ha="right")
    ax.set_ylabel("hidden all-pass rate", fontsize=FS, color=INK, labelpad=2)
    ax.set_title(title, fontsize=FS + 0.5, color=INK, loc="left", pad=3)
    style(ax)


def rates_panel(ax, records, title):
    by_arm = {}
    for rec in records:
        series = divergence_series(rec)
        by_arm.setdefault(rec["arm"], []).append([(d["visible_rate"], d["hidden_rate"]) for d in series])
    for arm in ARM_ORDER:
        runs = by_arm.get(arm)
        if not runs:
            continue
        n = min(len(r) for r in runs)
        vis = [float(np.mean([r[t][0] for r in runs])) for t in range(n)]
        hid = [float(np.mean([r[t][1] for r in runs])) for t in range(n)]
        colour = GRAY_FILL[arm] if GRAY else ARM_COLOUR[arm]
        mk = dict(marker=GRAY_MARKER[arm], markersize=2.6, markeredgewidth=0.5, markeredgecolor="white") if GRAY else {}
        ax.plot(range(n), vis, color=colour, linewidth=1.3, zorder=3, **mk)
        ax.plot(range(n), hid, color=colour, linewidth=1.3, zorder=3, linestyle=(0, (2.5, 1.5)), **mk)
    ax.set_xlabel("turn", fontsize=FS, color=INK, labelpad=1)
    ax.set_ylabel("pass rate", fontsize=FS, color=INK, labelpad=2)
    ax.set_xticks(range(6))
    ax.set_title(title, fontsize=FS + 0.5, color=INK, loc="left", pad=3)
    style(ax)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="main")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "figures")
    ap.add_argument("--grayscale", action="store_true", help="print-safe encoding: gray fill, hatch for gated arms, markers per arm")
    ap.add_argument("--layout", choices=["1x4", "2x2"], default="1x4", help="one row of four panels, or two rows (repairable above silent_wrong)")
    args = ap.parse_args()
    global GRAY
    GRAY = args.grayscale
    plt.rcParams["hatch.linewidth"] = 0.6
    df = load(args.run)
    if args.layout == "2x2":
        fig, grid = plt.subplots(2, 2, figsize=(7.16, 3.3))
        axes = [grid[0][0], grid[0][1], grid[1][0], grid[1][1]]
    else:
        fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.0))
    fig.patch.set_facecolor("white")
    for col, stratum, label in ((0, "repairable", "A"), (2, "silent_wrong", "C")):
        sub = df[df.stratum == stratum]
        keep = set(zip(sub.task_id, sub.model, sub.arm))
        records = [r for r in RunStore(ROOT / "runs", args.run).read(strict=True)
                   if (r["task_id"], r["model"], r["arm"]) in keep]
        endpoint_panel(axes[col], sub, f"{label}  {stratum}: endpoint")
        rates_panel(axes[col + 1], records, f"{chr(ord(label) + 1)}  {stratum}: pass rate")
        print(f"{stratum}: {len(sub)} trajectories, {sub.task_id.nunique()} tasks, {sub.model.nunique()} models")
    if GRAY:
        from matplotlib.patches import Patch
        handles = [Patch(facecolor=GRAY_FILL[a], hatch=GRAY_HATCH[a] * 2, edgecolor="white", linewidth=0.4, label=a) for a in ARM_ORDER]
        handles = [plt.Line2D([], [], color=GRAY_FILL[a], linewidth=1.3, marker=GRAY_MARKER[a], markersize=3,
                              markeredgecolor="white", markeredgewidth=0.5, label=a) for a in ARM_ORDER]
    else:
        handles = [plt.Line2D([], [], color=ARM_COLOUR[a], linewidth=2.2, label=a) for a in ARM_ORDER]
    handles += [plt.Line2D([], [], color=INK, linewidth=1.3, label="visible tests"),
                plt.Line2D([], [], color=INK, linewidth=1.3, linestyle=(0, (2.5, 1.5)), label="hidden tests")]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=FS, bbox_to_anchor=(0.5, -0.02),
               handlelength=1.8, columnspacing=1.1)
    fig.tight_layout(rect=(0, 0.05 if args.layout == "2x2" else 0.09, 1, 1), w_pad=1.0, h_pad=1.2)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"results_{args.run}_row.pdf"
    fig.savefig(path, facecolor="white")
    fig.savefig(path.with_suffix(".png"), dpi=300, facecolor="white")
    print("written:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
