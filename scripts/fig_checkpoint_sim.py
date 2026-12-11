"""A plainer figure of the no-form simulation for the checkpoint: improvement (positive = better), one row per world.

Left: what the fast state adds on top of the slow one (the pre-registered H1 comparison).
Right: what the one-state filter F1 adds on top of B2.
Reads results/false_positive_sim_runs_f100.csv. Usage: .venv/bin/python -m scripts.fig_checkpoint_sim
With the argument "finished": reads the finished-games-only runs and writes paper/figures/fig_sim_finished.png.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import ROOT

ROWS = [("real", "Real games"),
        ("fixed", "Simulated, no form:\nnothing to find"),
        ("updating", "Simulated, no form:\nrating over-reacts to luck"),
        ("drift", "Simulated, no form:\nrating lags changing skill")]
REAL, NULL, INK, MUTED = "#1f5fbf", "#8a8f98", "#1d1f23", "#5b606a"


def main():
    fin = "finished" in sys.argv[1:]
    d = pd.read_csv(os.path.join(ROOT, "results", "false_positive_sim_runs_f100" + ("_finished" if fin else "") + ".csv"))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True)
    rng = np.random.default_rng(0)
    for ax, col, title in ((axes[0], "gain_h1", "A. What the fast state adds\n(two states vs slow state only)"),
                           (axes[1], "gain_1k", "B. What one state adds\n(F1 vs the rating model B2)")):
        for i, (w, _) in enumerate(ROWS):
            v = -d.loc[d["world"] == w, col].values * 1e4  # improvement, x 1e-4 nats per game
            y = len(ROWS) - 1 - i + rng.uniform(-0.12, 0.12, len(v))
            if w == "real":
                ax.scatter(v, y, s=70, color=REAL, zorder=3, edgecolor="white", linewidth=1.5)
                ax.annotate(f"{v[0]:.1f}", (v[0], y[0]), xytext=(0, -15), textcoords="offset points",
                            ha="center", fontsize=8, color=INK)
            else:
                ax.scatter(v, y, s=9, color=NULL, alpha=0.55, linewidth=0)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("improvement in log-loss (×10⁻⁴ nats per game; right = better)", fontsize=8, color=MUTED)
        ax.tick_params(labelsize=8, colors=MUTED)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="x", color="#e3e5e8", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(ROWS)))
    axes[0].set_yticklabels([lab for _, lab in ROWS][::-1], fontsize=8, color=INK)
    axes[0].tick_params(axis="y", length=0)
    axes[1].tick_params(axis="y", length=0)
    fig.tight_layout()
    out = (os.path.join(ROOT, "paper", "figures", "fig_sim_finished.png") if fin
           else os.path.join(ROOT, "checkpoint", "fig_sim_simple.png"))
    fig.savefig(out, dpi=200)
    print(out)


if __name__ == "__main__":
    main()
