#!/usr/bin/env python
"""Single-column figures of the paired contrasts, replacing the estimate
tables (a fourth, contrasts_combined, joins (1) and (2) in one panel): (1) main-run contrasts by stratum as grouped bars with intervals;
(2) main run beside replication as paired bars; (3) original versus corrected
harness as a slope chart. Data: data/audit/analysis_{main,evalplus}_hidden_all_passed_by-stratum.json
and data/audit/reruns_d36_d37.json. Filled bars or markers: Holm p < 0.05
within the family; hatched or hollow otherwise.

    python scripts/make_figure_contrasts.py --out ../Paper/draft/figures
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Helvetica Neue", "Arial", "DejaVu Sans"],
                     "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True})
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_figures import ARM_COLOUR, GRID, INK, MUTED  # noqa: E402

FS = 7
CONTRASTS = [("EXEC-F", "N"), ("ALL-F", "EXEC-F"), ("EXEC-G", "EXEC-F"), ("ALL-G", "ALL-F")]
SHORT = {("EXEC-F", "N"): "EXEC-F − N", ("ALL-F", "EXEC-F"): "ALL-F − EXEC-F",
         ("EXEC-G", "EXEC-F"): "EXEC-G − EXEC-F", ("ALL-G", "ALL-F"): "ALL-G − ALL-F"}
plt.rcParams["hatch.linewidth"] = 0.6


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=FS, length=2, pad=1.5)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5, alpha=0.7); ax.set_axisbelow(True)
    ax.axhline(0, color=INK, linewidth=0.7, zorder=2)


def rows(run, strata):
    m = json.loads((ROOT / "data" / "audit" / f"analysis_{run}_hidden_all_passed_by-stratum.json").read_text())
    out = {}
    for st in strata:
        for a, b in CONTRASTS:
            c = next(x for x in m["contrasts"] if x["stratum"] == st and x["a"] == a and x["b"] == b)
            out[(st, a, b)] = (c["estimate"], c["ci_low"], c["ci_high"], c["holm"] < 0.05, c["n_discordant"])
    return out


def bar(ax, x, d, lo, hi, colour, sig, width):
    ax.bar([x], [d], width=width, color=colour if sig else "white", edgecolor=colour, linewidth=0.9,
           hatch=None if sig else "////", zorder=3)
    ax.errorbar([x], [d], yerr=[[d - lo], [hi - d]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=4)


def fig_main(out):
    data = rows("main", ["repairable", "silent_wrong", "signal_only"])
    fig, ax = plt.subplots(figsize=(3.45, 3.7))
    width, gap = 0.8, 1.2
    x = 0; ticks = []; names = []
    for st in ["repairable", "silent_wrong", "signal_only"]:
        x0 = x
        for a, b in CONTRASTS:
            d, lo, hi, sig, k = data[(st, a, b)]
            bar(ax, x, d, lo, hi, ARM_COLOUR[a], sig, width)
            ax.text(x, (hi + 0.02) if d >= 0 else (lo - 0.02), f"{d:+.2f}", ha="center", va="bottom" if d >= 0 else "top",
                    fontsize=FS - 1.2, color=INK, zorder=5)
            ticks.append(x); names.append(SHORT[(a, b)]); x += 1
        ax.text((x0 + x - 1) / 2, 0.49, st, ha="center", va="bottom", fontsize=FS, color=INK, style="italic")
        x += gap
    ax.set_xticks(ticks); ax.set_xticklabels(names, rotation=90, fontsize=FS - 1.2, color=INK)
    ax.set_ylim(-0.24, 0.57); ax.set_yticks([-0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4])
    ax.set_ylabel("paired difference", fontsize=FS, color=INK, labelpad=2)
    style(ax)
    handles = [Patch(facecolor=INK, label="Holm p < 0.05"), Patch(facecolor="white", edgecolor=INK, hatch="////", label="not significant")]
    ax.legend(handles=handles, fontsize=FS - 1, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.4, borderaxespad=0, columnspacing=1.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "contrasts_main.pdf", facecolor="white"); fig.savefig(out / "contrasts_main.png", dpi=300, facecolor="white")


def fig_replication(out):
    main = rows("main", ["repairable", "silent_wrong"]); rep = rows("evalplus", ["repairable", "silent_wrong"])
    fig, ax = plt.subplots(figsize=(3.45, 3.7))
    width, gap = 0.42, 1.0
    x = 0; ticks = []; names = []
    for st in ["repairable", "silent_wrong"]:
        x0 = x
        for a, b in CONTRASTS:
            for run, data, off in (("main", main, -width / 2), ("rep", rep, width / 2)):
                d, lo, hi, sig, k = data[(st, a, b)]
                colour = ARM_COLOUR[a]
                ax.bar([x + off], [d], width=width, color=colour if run == "main" else "white", edgecolor=colour, linewidth=0.9,
                       hatch=None if run == "main" else "////", alpha=1.0 if sig else 0.45, zorder=3)
                ax.errorbar([x + off], [d], yerr=[[d - lo], [hi - d]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5, zorder=4)
                ax.text(x + off, (hi + 0.015) if d >= 0 else (lo - 0.015), f"{d:+.2f}", ha="center", va="bottom" if d >= 0 else "top",
                        fontsize=FS - 1.2, color=INK if sig else MUTED, rotation=90, zorder=5)
            ticks.append(x); names.append(SHORT[(a, b)]); x += 1.1
        ax.text((x0 + x - 1.1) / 2, 0.45, st, ha="center", va="bottom", fontsize=FS, color=INK, style="italic")
        x += gap
    ax.set_xticks(ticks); ax.set_xticklabels(names, rotation=90, fontsize=FS - 1.2, color=INK)
    ax.set_ylim(-0.3, 0.56); ax.set_yticks([-0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4])
    ax.set_ylabel("paired difference", fontsize=FS, color=INK, labelpad=2)
    style(ax)
    handles = [Patch(facecolor=INK, label="main run"), Patch(facecolor="white", edgecolor=INK, hatch="////", label="replication"),
               Patch(facecolor=INK, alpha=0.45, label="faded: not significant")]
    ax.legend(handles=handles, fontsize=FS - 1.2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.3, borderaxespad=0, columnspacing=0.9)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "contrasts_replication.pdf", facecolor="white"); fig.savefig(out / "contrasts_replication.png", dpi=300, facecolor="white")


def corrected_rows():
    r = json.loads((ROOT / "data" / "audit" / "reruns_d36_d37.json").read_text())
    d36, d37 = r["D36"], r["D37"]
    fam = {f["contrast"]: f["holm_p"] for f in d36["family"]}
    def row(label, arm, orig, corr, sig):
        return (label, arm, orig["d"], corr["d"], corr["ci95"][0], corr["ci95"][1], sig, orig["k_discordant"], corr["k_discordant"])
    return [
        row("ALL-F−EXEC-F, main silent_wrong", "ALL-F", d36["main_silent_wrong"]["original_ALLF_minus_EXECF"], d36["main_silent_wrong"]["ALLF_fixed_minus_EXECF_sameday"], fam["main_silent_wrong"] < 0.05),
        row("ALL-F−EXEC-F, repl. silent_wrong", "ALL-F", d36["replication_silent_wrong"]["original_ALLF_minus_EXECF"], d36["replication_silent_wrong"]["ALLF_fixed_minus_EXECF_sameday"], fam["replication_silent_wrong"] < 0.05),
        row("ALL-F−EXEC-F, repairable sample", "ALL-F", d36["repairable_subsample"]["original_ALLF_minus_EXECF_same_cells"], d36["repairable_subsample"]["ALLF_fixed_minus_EXECF_sameday"], False),
        row("ALL-F−EXEC-F, saturated", "ALL-F", {"d": 0.025, "k_discordant": 9}, d36["saturated"]["ALLF_fixed_minus_EXECF_postgreenA"], False),
        row("EXEC-G−EXEC-F, main signal_only", "EXEC-G", d37["main_signal_only"]["original_EXECG_minus_EXECF"], d37["main_signal_only"]["EXECG_aligned_minus_EXECF_sameday"], False),
        row("EXEC-G−EXEC-F, repl. silent_wrong", "EXEC-G", d37["replication_silent_wrong"]["original_EXECG_minus_EXECF"], d37["replication_silent_wrong"]["EXECG_aligned_minus_EXECF_sameday"], False),
    ]


def fig_corrected(out):
    data = corrected_rows()
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    short = {"ALL-F\u2212EXEC-F, main silent_wrong": "main silent_wrong", "ALL-F\u2212EXEC-F, repl. silent_wrong": "repl. silent_wrong",
             "ALL-F\u2212EXEC-F, repairable sample": "repairable sample", "ALL-F\u2212EXEC-F, saturated": "saturated",
             "EXEC-G\u2212EXEC-F, main signal_only": "main signal_only", "EXEC-G\u2212EXEC-F, repl. silent_wrong": "repl. silent_wrong"}
    headers = {0: "ALL-F \u2212 EXEC-F (newline correction)", 4: "EXEC-G \u2212 EXEC-F (aligned feedback)"}
    y = 0; ticks = []; labels = []
    for i, (label, arm, orig, d, lo, hi, sig, k0, k1) in enumerate(data):
        if i in headers:
            if i: y -= 0.7
            ax.text(-0.21, y + 0.55, headers[i], fontsize=FS - 0.5, color=INK, style="italic", weight="bold", va="bottom", ha="left")
        colour = ARM_COLOUR[arm]
        ax.plot([lo, hi], [y, y], color=colour, linewidth=1.6, solid_capstyle="round", alpha=0.45, zorder=2)
        ax.plot([orig, d], [y, y], color=MUTED, linewidth=0.9, zorder=3)
        ax.plot([orig], [y], marker="s", markersize=4.2, color="white", markeredgecolor=MUTED, markeredgewidth=1.1, zorder=4)
        ax.plot([d], [y], marker="o", markersize=5, color=colour if sig else "white", markeredgecolor=colour, markeredgewidth=1.2, zorder=5)
        ax.text(0.15, y, f"{orig:+.3f} to {d:+.3f}", fontsize=FS - 1.2, color=INK, va="center", ha="left")
        ax.text(0.42, y, f"k={k0}/{k1}", fontsize=FS - 1.2, color=MUTED, va="center", ha="left")
        ticks.append(y); labels.append(short[label]); y -= 1
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=FS - 0.5, color=INK)
    ax.set_xlim(-0.22, 0.56); ax.set_ylim(y + 0.4, 1.3)
    ax.set_xticks([-0.2, -0.1, 0.0, 0.1]); ax.set_xlabel("paired difference, hidden all-pass", fontsize=FS, color=INK, labelpad=2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=FS, length=2, pad=1.5)
    ax.xaxis.grid(True, color=GRID, linewidth=0.5, alpha=0.7); ax.set_axisbelow(True)
    ax.axvline(0, color=INK, linewidth=0.7, linestyle=(0, (2, 1.5)), zorder=1)
    handles = [Line2D([], [], marker="s", color="white", markeredgecolor=MUTED, markeredgewidth=1.1, markersize=4.2, linestyle="none", label="original harness"),
               Line2D([], [], marker="o", color=INK, markersize=5, linestyle="none", label="corrected (filled: Holm p < 0.05)"),
               Line2D([], [], color=MUTED, linewidth=1.6, alpha=0.45, label="95% interval")]
    ax.legend(handles=handles, fontsize=FS - 1.2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.2, borderaxespad=0, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "contrasts_corrected.pdf", facecolor="white"); fig.savefig(out / "contrasts_corrected.png", dpi=300, facecolor="white")


def fig_combined(out):
    """Main run beside replication for repairable and silent_wrong, main run alone for
    signal_only (the replication has at most one discordant pair there)."""
    main = rows("main", ["repairable", "silent_wrong", "signal_only"]); rep = rows("evalplus", ["repairable", "silent_wrong"])
    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    width, gap = 0.42, 0.9
    x = 0; ticks = []; names = []
    for st in ["repairable", "silent_wrong", "signal_only"]:
        x0 = x
        for a, b in CONTRASTS:
            runs = (("main", main, -width / 2), ("rep", rep, width / 2)) if st != "signal_only" else (("main", main, 0.0),)
            for run, data, off in runs:
                d, lo, hi, sig, k = data[(st, a, b)]
                colour = ARM_COLOUR[a]
                ax.bar([x + off], [d], width=width, color=colour if run == "main" else "white", edgecolor=colour, linewidth=0.9,
                       hatch=None if run == "main" else "////", alpha=1.0 if sig else 0.45, zorder=3)
                ax.errorbar([x + off], [d], yerr=[[d - lo], [hi - d]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5, zorder=4)
                ax.text(x + off, (hi + 0.015) if d >= 0 else (lo - 0.015), f"{d:+.2f}", ha="center", va="bottom" if d >= 0 else "top",
                        fontsize=FS - 1.2, color=INK if sig else MUTED, rotation=90, zorder=5)
            ticks.append(x); names.append(SHORT[(a, b)]); x += 1.1
        ax.text((x0 + x - 1.1) / 2, 0.50, st, ha="center", va="bottom", fontsize=FS, color=INK, style="italic")
        x += gap
    ax.set_xticks(ticks); ax.set_xticklabels(names, rotation=90, fontsize=FS - 1.2, color=INK)
    ax.set_ylim(-0.3, 0.62); ax.set_yticks([-0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_ylabel("paired difference", fontsize=FS, color=INK, labelpad=2)
    style(ax)
    handles = [Patch(facecolor=INK, label="main run"), Patch(facecolor="white", edgecolor=INK, hatch="////", label="replication"),
               Patch(facecolor=INK, alpha=0.45, label="faded: not significant")]
    ax.legend(handles=handles, fontsize=FS - 1.2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.3, borderaxespad=0, columnspacing=0.9)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "contrasts_combined.pdf", facecolor="white"); fig.savefig(out / "contrasts_combined.png", dpi=300, facecolor="white")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "figures")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    fig_main(a.out); fig_replication(a.out); fig_corrected(a.out); fig_combined(a.out)
    print("wrote contrasts_main, contrasts_replication, contrasts_corrected, contrasts_combined in", a.out)


if __name__ == "__main__":
    main()
