#!/usr/bin/env python
"""Mixture-sensitivity figure for the stopping-policy comparison (Section IV-H).

Expected hidden-pass rate of a policy applied to visible-passing programs as a
function of q, the share of silently wrong programs among them:
continuing scores q r + (1 - q) s, stopping at green scores 1 - q.
Rates r (repair, silent_wrong) and s (preservation, saturated) are read from
data/audit/mixture_sensitivity.json (written by analyse_mixture.py), so the
figure is regenerated from the same numbers the text reports.

    python scripts/make_figure_q.py --out ../Paper/draft/figures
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_figures import ARM_COLOUR, GRID, INK, MUTED  # noqa: E402

FS = 7
GRAY_LINES = [  # --grayscale: level + style carry identity
    ("A", "finalise (A)", "#111111", "-"),
    ("B", "revise (B)", "#6e6e6e", "-"),
    ("N_main", "control (N)", "#a8a8a8", "-."),
]
LINES = [  # key in the audit file, legend label, colour (Okabe-Ito; A keeps the EXEC-F arm colour), linestyle
    ("A", "finalise (A)", ARM_COLOUR["EXEC-F"], "-"),
    ("B", "revise (B)", "#009E73", "-"),
    ("N_main", "control (N)", "#CC79A7", "-."),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit", type=Path, default=ROOT / "data" / "audit" / "mixture_sensitivity.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "figures")
    ap.add_argument("--grayscale", action="store_true")
    a = ap.parse_args()
    lines = GRAY_LINES if a.grayscale else LINES
    m = json.loads(a.audit.read_text())
    src = m["sources"]["sequential_probe_D32"]
    q_study = m["q_study"]
    q = np.linspace(0, 1, 201)

    fig, ax = plt.subplots(figsize=(3.45, 1.40))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=FS, length=2, pad=1.5)
    ax.yaxis.grid(True, color=GRID, linewidth=0.5, alpha=0.7); ax.set_axisbelow(True)

    ax.plot(q, 1 - q, color=INK, linestyle="--", linewidth=1.0, label="stop at green", zorder=3)
    for key, label, colour, ls in lines:
        r, s = src[key]["repair_rate_r"], src[key]["preservation_rate_s"]
        y = q * r + (1 - q) * s
        ax.plot(q, y, color=colour, linestyle=ls, linewidth=1.3, label=label, zorder=3)
        qs = src[key]["q_star"]
        ax.plot([qs], [1 - qs], marker="o", markersize=3.2, color=colour, markeredgecolor="white",
                markeredgewidth=0.6, zorder=5)
        ax.annotate(f"{qs:.2f}", (qs, 1 - qs), xytext=(4, 4), textcoords="offset points",
                    fontsize=FS - 1, color=INK, ha="left", va="bottom", zorder=6)

    ax.axvline(q_study, color=MUTED, linewidth=0.7, linestyle=":", zorder=2)
    ax.text(q_study + 0.012, 0.985, f"measured q = {q_study:.3f}", fontsize=FS - 1, color=MUTED,
            ha="left", va="top")

    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("q: share of silently wrong programs among visible-passing ones", fontsize=FS, color=INK, labelpad=2)
    ax.set_ylabel("expected hidden pass", fontsize=FS, color=INK, labelpad=2)
    ax.legend(fontsize=FS - 1, frameon=False, loc="lower left", bbox_to_anchor=(0.17, -0.01),
              handlelength=1.6, labelspacing=0.18, borderaxespad=0)
    fig.tight_layout(pad=0.3)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "q_tradeoff.pdf"
    fig.savefig(path, facecolor="white")
    fig.savefig(path.with_suffix(".png"), dpi=300, facecolor="white")
    print("wrote", path)


if __name__ == "__main__":
    main()
