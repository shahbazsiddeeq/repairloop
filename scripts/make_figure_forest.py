#!/usr/bin/env python
"""Forest plots of the paired contrasts, replacing the estimate tables.

(A) Pre-registered contrasts on hidden_all_passed in the main run, by stratum.
(B) The same contrasts in the EvalPlus replication (signal_only omitted: at
    most one discordant pair). (C) The harness-affected contrasts, original
    estimate beside the corrected rerun. Every point is a paired within-cell
    difference with its cluster-bootstrap 95% interval; filled markers mark
    Holm p < 0.05 within the stratum family (panel C: the newline family of
    two; other corrected rows are nominal and drawn hollow with the interval).
    k = discordant pairs. Reads data/audit/analysis_{main,evalplus}_hidden_all_passed_by-stratum.json
    and data/audit/reruns_d36_d37.json.

    python scripts/make_figure_forest.py --out ../Paper/draft/figures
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
from matplotlib.transforms import blended_transform_factory as blend  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_figures import ARM_COLOUR, GRID, INK, MUTED  # noqa: E402

FS = 7
PANEL_BG = "#f3f4f6"
BAND = "#ffffff"
HEADER_BG = "#2f3640"
CONTRASTS = [("EXEC-F", "N"), ("ALL-F", "EXEC-F"), ("EXEC-G", "EXEC-F"), ("ALL-G", "ALL-F")]
STRATA = [("repairable", "repairable"), ("silent_wrong", "silent_wrong"), ("signal_only", "signal_only")]


def style(ax, title):
    from matplotlib.patches import Rectangle
    ax.set_facecolor("white")
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK, labelsize=FS, length=0, pad=2)
    ax.xaxis.grid(True, color="#d0d3d8", linewidth=0.5); ax.set_axisbelow(True)
    ax.axvline(0, color=INK, linewidth=0.8, linestyle=(0, (2, 1.5)), zorder=2)
    ax.add_patch(Rectangle((0, 1.0), 1, 0.075, transform=ax.transAxes, clip_on=False, facecolor=HEADER_BG, edgecolor="none"))
    ax.text(0.015, 1.037, title, transform=ax.transAxes, fontsize=FS + 1, color="white", va="center", ha="left")


def bands(ax, groups):
    for i, (top, bottom) in enumerate(groups):
        ax.axhspan(bottom, top, color=PANEL_BG if i % 2 == 0 else BAND, zorder=0.5, linewidth=0)


def load_rows(run, strata):
    m = json.loads((ROOT / "data" / "audit" / f"analysis_{run}_hidden_all_passed_by-stratum.json").read_text())
    rows = []
    for key, label in strata:
        for a, b in CONTRASTS:
            c = next(x for x in m["contrasts"] if x["stratum"] == key and x["a"] == a and x["b"] == b)
            rows.append((label, f"{a} \u2212 {b}", a, c["estimate"], c["ci_low"], c["ci_high"], c["holm"] < 0.05, c["n_discordant"]))
    return rows


def forest(ax, rows, title, xlim, xfrac):
    y = 0; ticks = []; labels = []; groups = []; gtop = None
    for i, (stratum, name, arm, d, lo, hi, sig, k) in enumerate(rows):
        if i == 0 or rows[i - 1][0] != stratum:
            if i:
                groups.append((gtop, y + 0.5)); y -= 0.75
            gtop = y + 0.65
            ax.text(0.012, y + 0.55, stratum, fontsize=FS, color=INK, style="italic", weight="bold", va="bottom", ha="left",
                    transform=blend(ax.transAxes, ax.transData))
        colour = ARM_COLOUR[arm]
        ax.plot([lo, hi], [y, y], color=colour, linewidth=1.8, solid_capstyle="round", zorder=3)
        ax.plot([d], [y], marker="o", markersize=5, color=colour if sig else "white", markeredgecolor=colour, markeredgewidth=1.2, zorder=4)
        ax.text(xfrac, y, f"{d:+.3f} (k={k})", fontsize=FS - 1.2, color=INK, va="center", ha="left", transform=blend(ax.transAxes, ax.transData))
        ticks.append(y); labels.append(name); y -= 1
    groups.append((gtop, y + 0.5)); bands(ax, groups)
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=FS - 0.8, color=INK)
    ax.set_xlim(*xlim); ax.set_ylim(y + 0.5, 1.15)
    ax.set_xticks([t for t in (-0.2, 0.0, 0.4) if xlim[0] <= t <= xlim[1]])
    style(ax, title)


def corrected_rows():
    r = json.loads((ROOT / "data" / "audit" / "reruns_d36_d37.json").read_text())
    d36, d37 = r["D36"], r["D37"]
    def row(label, arm, orig, corr, sig):
        return (label, arm, orig["d"], corr["d"], corr["ci95"][0], corr["ci95"][1], sig, orig["k_discordant"], corr["k_discordant"])
    fam = {f["contrast"]: f["holm_p"] for f in d36["family"]}
    return [
        row("main silent_wrong", "ALL-F", d36["main_silent_wrong"]["original_ALLF_minus_EXECF"], d36["main_silent_wrong"]["ALLF_fixed_minus_EXECF_sameday"], fam["main_silent_wrong"] < 0.05),
        row("repl. silent_wrong", "ALL-F", d36["replication_silent_wrong"]["original_ALLF_minus_EXECF"], d36["replication_silent_wrong"]["ALLF_fixed_minus_EXECF_sameday"], fam["replication_silent_wrong"] < 0.05),
        row("repairable sample", "ALL-F", d36["repairable_subsample"]["original_ALLF_minus_EXECF_same_cells"], d36["repairable_subsample"]["ALLF_fixed_minus_EXECF_sameday"], False),
        row("saturated", "ALL-F", {"d": 0.025, "k_discordant": 9}, d36["saturated"]["ALLF_fixed_minus_EXECF_postgreenA"], False),
        row("main signal_only", "EXEC-G", d37["main_signal_only"]["original_EXECG_minus_EXECF"], d37["main_signal_only"]["EXECG_aligned_minus_EXECF_sameday"], False),
        row("repl. silent_wrong", "EXEC-G", d37["replication_silent_wrong"]["original_EXECG_minus_EXECF"], d37["replication_silent_wrong"]["EXECG_aligned_minus_EXECF_sameday"], False),
    ]


def panel_corrected(ax, rows, xlim, xfrac):
    ticks = []; labels = []; y = 0; groups = []; gtop = None
    headers = {0: "ALL-F \u2212 EXEC-F (newline)", 4: "EXEC-G \u2212 EXEC-F (aligned)"}
    for i, (label, arm, orig, d, lo, hi, sig, k0, k1) in enumerate(rows):
        if i in headers:
            if i:
                groups.append((gtop, y + 0.5)); y -= 0.75
            gtop = y + 0.65
            ax.text(0.012, y + 0.55, headers[i], fontsize=FS, color=INK, style="italic", weight="bold", va="bottom", ha="left",
                    transform=blend(ax.transAxes, ax.transData))
        colour = ARM_COLOUR[arm]
        ax.plot([orig], [y + 0.17], marker="s", markersize=4, color="white", markeredgecolor=MUTED, markeredgewidth=1.0, zorder=3)
        ax.plot([lo, hi], [y - 0.17, y - 0.17], color=colour, linewidth=1.8, solid_capstyle="round", zorder=3)
        ax.plot([d], [y - 0.17], marker="o", markersize=5, color=colour if sig else "white", markeredgecolor=colour, markeredgewidth=1.2, zorder=4)
        ax.text(xfrac, y, f"{orig:+.3f}to{d:+.3f} ({k0}/{k1})", fontsize=FS - 1.2, color=INK, va="center", ha="left", transform=blend(ax.transAxes, ax.transData))
        ticks.append(y); labels.append(label); y -= 1
    groups.append((gtop, y + 0.5)); bands(ax, groups)
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=FS - 0.8, color=INK)
    ax.set_xlim(*xlim); ax.set_ylim(y + 0.5, 1.15); ax.set_xticks([-0.1, 0.0, 0.1])
    style(ax, "C  Original vs. corrected")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "figures")
    a = ap.parse_args()
    fig = plt.figure(figsize=(7.16, 3.3))
    axes = [fig.add_axes([0.125, 0.20, 0.215, 0.66]), fig.add_axes([0.465, 0.20, 0.195, 0.66]), fig.add_axes([0.775, 0.20, 0.205, 0.66])]
    forest(axes[0], load_rows("main", STRATA), "A  Main run", (-0.22, 0.90), 0.58)
    forest(axes[1], load_rows("evalplus", STRATA[:2]), "B  Replication", (-0.27, 0.95), 0.58)
    panel_corrected(axes[2], corrected_rows(), (-0.2, 0.5), 0.43)
    for ax in axes:
        ax.set_xlabel("paired difference (hidden all-pass)", fontsize=FS, color=INK, labelpad=2)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", color=INK, markersize=5, linestyle="none", label="Holm p < 0.05"),
               Line2D([], [], marker="o", color="white", markeredgecolor=INK, markeredgewidth=1.2, markersize=5, linestyle="none", label="not significant"),
               Line2D([], [], color=INK, linewidth=1.8, label="95% cluster-bootstrap interval"),
               Line2D([], [], marker="s", color="white", markeredgecolor=MUTED, markeredgewidth=1.0, markersize=4, linestyle="none", label="original estimate (C)")]
    handles += [Line2D([], [], color=ARM_COLOUR[a], linewidth=2.2, label=f"{a} \u2212 {b}") for a, b in CONTRASTS]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=FS - 0.5, bbox_to_anchor=(0.5, 0.0), handlelength=1.6, columnspacing=1.2)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "contrasts_forest.pdf"
    fig.savefig(path, facecolor="white"); fig.savefig(path.with_suffix(".png"), dpi=300, facecolor="white")
    print("wrote", path)


if __name__ == "__main__":
    main()
