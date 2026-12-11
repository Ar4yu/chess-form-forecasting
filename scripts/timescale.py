"""Draft analysis: does the post-streak residual depend on how long the player waited before the next game?

Form (tilt) should fade within minutes or hours; rating lag should persist for days. So for games after 2+ losses
(or 2+ wins), compare the residual (score minus B2) with games after no streak, split by the gap since the
player's previous game in the same pool.

Usage: .venv/bin/python -m scripts.timescale   (after scripts.run_baselines)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.bootstrap import player_bootstrap
from src.data import ROOT

SEED = 0
BINS = [0, 120, 600, 3600, 12 * 3600, 3 * 86400, np.inf]
LABELS = ["<2 min", "2-10 min", "10-60 min", "1-12 h", "12 h-3 d", ">3 d"]


def diff_by_gap(df, col, value):
    """Per gap bin: mean of `value` after a streak of 2+ (in `col`) minus mean after no streak, with a 95%
    player-bootstrap interval of the difference (seed 0, 500 resamples). df needs gap_bin, player, loss_streak,
    win_streak."""
    pts = []
    for b in LABELS:
        d = df[df["gap_bin"] == b]
        streak = (d[col] >= 2).astype(float).values
        base = (d["loss_streak"] + d["win_streak"] == 0).astype(float).values
        keep = (streak + base) > 0
        d, streak = d[keep], streak[keep]
        if streak.sum() < 30 or (1 - streak).sum() < 30:
            pts.append((b, np.nan, np.nan, np.nan, int(streak.sum())))
            continue
        # difference of means within resample: sum(v*streak)/sum(streak) - sum(v*base)/sum(base)
        v = d[value].values
        vals = np.column_stack([v * streak, streak, v * (1 - streak), 1 - streak])
        uniq, codes = np.unique(d["player"].values, return_inverse=True)
        sums = np.zeros((len(uniq), 4))
        np.add.at(sums, codes, vals)
        rng = np.random.default_rng(SEED)
        draws = []
        for _ in range(500):
            w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
            t = w @ sums
            draws.append(t[0] / t[1] - t[2] / t[3])
        t = sums.sum(0)
        pts.append((b, t[0] / t[1] - t[2] / t[3], *np.percentile(draws, [2.5, 97.5]), int(t[1])))
    return pd.DataFrame(pts, columns=["gap", "diff", "lo", "hi", "n_streak_rows"])


def main():
    pred = pd.read_parquet(os.path.join(ROOT, "data", "predictions.parquet"))
    pred = pred[pred["gap_prev_s"].notna()].copy()
    pred["gap_bin"] = pd.cut(pred["gap_prev_s"], BINS, labels=LABELS, right=False)
    pred["resid"] = pred["score"] - pred["p_B2"]
    out = ["# Streak residual by time since the previous game (draft)", "",
           "Residual = score minus B2. Each cell: mean residual after a streak of 2+ minus mean residual after "
           "no streak, in the same gap bin, with 95% player-bootstrap intervals (seed 0, 500 resamples).", ""]
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for col, label, colour in (("loss_streak", "after 2+ losses", "tab:red"), ("win_streak", "after 2+ wins", "tab:green")):
        pts = diff_by_gap(pred, col, "resid")
        x = np.arange(len(LABELS)) + (0.08 if col == "win_streak" else -0.08)
        ax.errorbar(x, pts["diff"], yerr=[pts["diff"] - pts["lo"], pts["hi"] - pts["diff"]], fmt="o-",
                    color=colour, capsize=3, label=label)
        out += [f"## {label}", "", pts.to_markdown(index=False, floatfmt=".4f"), ""]
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(LABELS)))
    ax.set_xticklabels(LABELS)
    ax.set_xlabel("Time since the player's previous game in the same pool")
    ax.set_ylabel("Residual after streak minus residual after no streak")
    ax.set_title("Does the streak effect fade with time? (Jun-Dec 2017 test months)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "draft", "streak_by_gap.png"), dpi=150)
    with open(os.path.join(ROOT, "draft", "timescale.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
