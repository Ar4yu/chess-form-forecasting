"""Figure: the evaluation timeline (nine 2017 months, seven rolling test months, the held-out 2018 months).
A schematic, no data. Writes paper/figures/fig_timeline.png.

Usage: .venv/bin/python -m scripts.fig_timeline
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import ROOT

MONTHS = ["Apr\n2017", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan\n2018", "Feb"]
COL = {"fit": "#9aa5b1", "choose": "#d9a441", "test": "#2a6fdb", "held": "#ffffff"}


def main():
    fig, ax = plt.subplots(figsize=(6.6, 2.0), dpi=200)
    origins = list(range(2, 9))  # Jun .. Dec
    for row, t in enumerate(origins):
        y = len(origins) - row
        for m in range(t - 1):
            ax.add_patch(plt.Rectangle((m, y - 0.4), 0.95, 0.8, color=COL["fit"], lw=0))
        ax.add_patch(plt.Rectangle((t - 1, y - 0.4), 0.95, 0.8, color=COL["choose"], lw=0))
        ax.add_patch(plt.Rectangle((t, y - 0.4), 0.95, 0.8, color=COL["test"], lw=0))
    y = 0
    for m in range(9):
        ax.add_patch(plt.Rectangle((m, y - 0.4), 0.95, 0.8, color=COL["fit"], lw=0))
    for m in (9, 10):
        ax.add_patch(plt.Rectangle((m, y - 0.4), 0.95, 0.8, facecolor="white", edgecolor="#c0392b", lw=1.2,
                                   hatch="////"))
    ax.axvline(8.975, color="#333333", lw=0.8, ls="--")
    ax.set_xlim(-0.1, 11)
    ax.set_ylim(-0.7, len(origins) + 0.6)
    ax.set_xticks([m + 0.475 for m in range(11)])
    ax.set_xticklabels(MONTHS, fontsize=7)
    ax.set_yticks([0] + [len(origins) - r for r in range(len(origins))])
    ax.set_yticklabels(["2018 test"] + [f"origin {r + 1}" for r in range(len(origins))], fontsize=6.5)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL["fit"]), plt.Rectangle((0, 0), 1, 1, color=COL["choose"]),
               plt.Rectangle((0, 0), 1, 1, color=COL["test"]),
               plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#c0392b", hatch="////")]
    ax.legend(handles, ["fit", "choose settings (τ)", "score (test month)", "held out: scored once"], fontsize=6.5,
              loc="upper right", bbox_to_anchor=(1.0, 1.02), frameon=False)
    fig.tight_layout()
    out = os.path.join(ROOT, "paper", "figures", "fig_timeline.png")
    fig.savefig(out, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
