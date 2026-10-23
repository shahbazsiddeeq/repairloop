#!/usr/bin/env python
"""Study overview figure: four phases left to right, drawn at print width.

    python scripts/make_overview.py --out ../Paper/draft/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Helvetica Neue", "Arial", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True})
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID, PANEL = "#1b1b1b", "#555555", "#cfcfcf", "#f6f6f6"
HEAD = "#2f3b4a"
ARM = {"N": "#1b1b1b", "EXEC-F": "#5ab4e5", "EXEC-G": "#1f6fb2", "ALL-F": "#e8a317", "ALL-G": "#d35400"}
VIS, HID = "#bfe0f5", "#4a4a4a"
W, H = 7.16, 1.94
FS = 6.2


def box(ax, x, y, w, h, title, num):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=PANEL, ec=GRID, lw=0.6, zorder=1))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.24), w, 0.24, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=HEAD, ec=HEAD, lw=0.6, zorder=2))
    ax.add_patch(plt.Rectangle((x, y + h - 0.24), w, 0.08, fc=HEAD, ec=HEAD, lw=0, zorder=2))
    ax.add_patch(plt.Circle((x + 0.15, y + h - 0.12), 0.085, fc="white", ec="white", zorder=3))
    ax.text(x + 0.15, y + h - 0.12, str(num), ha="center", va="center", fontsize=7, color=HEAD, weight="bold", zorder=4)
    ax.text(x + 0.3, y + h - 0.12, title, ha="left", va="center", fontsize=7.2, color="white", weight="bold", zorder=4)


def chip(ax, x, y, text, fc, w=None, fs=FS, tc="white", ec=None):
    w = w or (0.045 * len(text) + 0.12)
    ax.add_patch(FancyBboxPatch((x, y), w, 0.17, boxstyle="round,pad=0,rounding_size=0.04",
                                fc=fc, ec=ec or fc, lw=0.6, zorder=3))
    ax.text(x + w / 2, y + 0.085, text, ha="center", va="center", fontsize=fs, color=tc, zorder=4,
            weight="bold" if tc == "white" else "normal")
    return w


def line(ax, x, y, text, fs=FS, color=INK, **kw):
    ax.text(x, y, text, ha="left", va="top", fontsize=fs, color=color, zorder=4, **kw)


def arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=13, lw=1.5, color=HEAD, zorder=5))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "figures")
    args = ap.parse_args()
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    fig.patch.set_facecolor("white")
    rend = fig.canvas.get_renderer()

    def tw(text, fs=FS, weight="normal"):
        t = ax.text(0, 0, text, fontsize=fs, weight=weight); bb = t.get_window_extent(rend); t.remove()
        return bb.width / fig.dpi

    gap, y0, hb = 0.16, 0.44, 1.46
    widths = [1.46, 1.56, 2.06, 1.6]
    xs = [0.0]
    for w in widths[:-1]:
        xs.append(xs[-1] + w + gap)
    top = y0 + hb - 0.24

    # 1 substrate and split
    x, w = xs[0], widths[0]
    box(ax, x, y0, w, hb, "Substrate and split", 1)
    line(ax, x + 0.08, top - 0.07, "BigCodeBench-Full, 1,096 tasks\n(44 excluded, reasons recorded)")
    line(ax, x + 0.08, top - 0.42, "each test suite split by hash:")
    bw = w - 0.16
    ax.add_patch(plt.Rectangle((x + 0.08, top - 0.76), bw * 0.4, 0.17, fc=VIS, ec=GRID, lw=0.5, zorder=3))
    ax.add_patch(plt.Rectangle((x + 0.08 + bw * 0.4, top - 0.76), bw * 0.6, 0.17, fc=HID, ec=HID, lw=0.5, zorder=3))
    ax.text(x + 0.08 + bw * 0.2, top - 0.675, "visible", ha="center", va="center", fontsize=FS, color=INK, zorder=4, weight="bold")
    ax.text(x + 0.08 + bw * 0.7, top - 0.675, "hidden", ha="center", va="center", fontsize=FS, color="white", zorder=4, weight="bold")
    ax.text(x + 0.08 + bw * 0.2, top - 0.8, "feedback\nonly", ha="center", va="top", fontsize=FS - 0.8, color=MUTED, zorder=4)
    ax.text(x + 0.08 + bw * 0.7, top - 0.8, "grading only,\nnever shown", ha="center", va="top", fontsize=FS - 0.8, color=MUTED, zorder=4)
    line(ax, x + 0.08, top - 1.04, "replication: HumanEval+, MBPP+\n(upstream base / plus split)", color=MUTED)

    # 2 shared first attempt and strata
    x, w = xs[1], widths[1]
    box(ax, x, y0, w, hb, "Shared first attempt", 2)
    line(ax, x + 0.08, top - 0.07, "one turn-0 program per cell\n(task x model, three models)")
    line(ax, x + 0.08, top - 0.42, "strata by what can still move\n(1,210 analysable cells):")
    rows = [("repairable  631", "#9cc3df", INK), ("silent_wrong  353", HID, INK), ("signal_only  226", "#bdbdbd", INK), ("saturated  2,076, excluded", "white", MUTED)]
    for i, (txt, col, tc) in enumerate(rows):
        yy = top - 0.68 - i * 0.155
        ax.add_patch(plt.Rectangle((x + 0.1, yy - 0.05), 0.1, 0.1, fc=col, ec=GRID if col == "white" else col, lw=0.5, zorder=3))
        ax.text(x + 0.26, yy, txt, ha="left", va="center", fontsize=FS, color=tc, zorder=4)

    # 3 arms
    x, w = xs[2], widths[2]
    box(ax, x, y0, w, hb, "Five arms, five turns", 3)
    cw, ch, cg = 0.56, 0.19, 0.06
    gx, gy = x + w - 0.08 - 2 * cw - cg, top - 0.44
    ax.text(gx + cw / 2, top - 0.08, "accept all", ha="center", va="top", fontsize=FS - 0.4, color=MUTED, zorder=4)
    ax.text(gx + cw + cg + cw / 2, top - 0.08, "gate: roll back", ha="center", va="top", fontsize=FS - 0.4, color=MUTED, zorder=4)
    ax.text(gx + cw + cg + cw / 2, top - 0.19, "visible regressions", ha="center", va="top", fontsize=FS - 0.4, color=MUTED, zorder=4)
    ax.text(gx - 0.06, gy + ch / 2, "execution\nfeedback", ha="right", va="center", fontsize=FS - 0.4, color=MUTED, zorder=4)
    ax.text(gx - 0.06, gy - ch - cg + ch / 2, "+ static\nfindings", ha="right", va="center", fontsize=FS - 0.4, color=MUTED, zorder=4)
    for (cxi, cyi, name) in ((gx, gy, "EXEC-F"), (gx + cw + cg, gy, "EXEC-G"), (gx, gy - ch - cg, "ALL-F"), (gx + cw + cg, gy - ch - cg, "ALL-G")):
        chip(ax, cxi, cyi, name, ARM[name], w=cw, fs=FS + 0.4)
    ny = gy - 2 * (ch + cg) - 0.04
    chip(ax, x + 0.1, ny, "N", ARM["N"], w=0.22, fs=FS + 0.4)
    ax.text(x + 0.38, ny + ch / 2, "control: no signal, \"review and improve\"", ha="left", va="center", fontsize=FS - 0.5, color=INK, zorder=4)
    line(ax, x + 0.08, top - 1.13, "K = 5 turns, no early stopping", color=MUTED)

    # 4 grading and analysis
    x, w = xs[3], widths[3]
    box(ax, x, y0, w, hb, "Hidden-test grading", 4)
    line(ax, x + 0.08, top - 0.07, "every candidate graded on\nboth sides, never fed back")
    line(ax, x + 0.08, top - 0.42, "endpoint: the deployed\nprogram passes every\nhidden test", weight="bold")
    line(ax, x + 0.08, top - 0.78, "paired contrasts within cell,\ncluster sign-flip p,\nHolm within stratum")
    line(ax, x + 0.08, top - 1.10, "also gap, quality, cost", color=MUTED)

    for i in range(3):
        arrow(ax, xs[i] + widths[i] + 0.015, xs[i + 1] - 0.015, y0 + hb / 2)

    # footer
    ax.add_patch(FancyBboxPatch((0, 0.04), W, 0.34, boxstyle="round,pad=0,rounding_size=0.05", fc="white", ec=GRID, lw=0.6, zorder=1))
    t1 = "Probes and reruns on the same cells: "
    ax.text(0.1, 0.285, t1, ha="left", va="center", fontsize=FS, color=INK, weight="bold", zorder=4)
    ax.text(0.1 + tw(t1, FS, "bold"), 0.285, "saturated cells (118), control wording, post-green wording A / B / C, randomized A/B rerun, corrected harness, five-arm corrected reruns",
            ha="left", va="center", fontsize=FS, color=INK, zorder=4)
    ax.text(0.1, 0.13, "Whole study: 15,871 trajectories, 79,355 recorded prompts audited for hidden-side content (0 leaks), serving provider verified on every call.",
            ha="left", va="center", fontsize=FS, color=MUTED, zorder=4)

    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "study_overview.pdf", facecolor="white")
    fig.savefig(args.out / "study_overview.png", dpi=300, facecolor="white")
    print("written:", args.out / "study_overview.pdf")


if __name__ == "__main__":
    main()
