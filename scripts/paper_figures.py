"""Figures for paper/draft_v0.md (at most 6). Figure 1 is built here; the others are copied from draft/.

Figure 1 (key figure v2): residual after k consecutive losses / wins, 2017 test months, all players and established
players, beside three references: the streak-selection null (ratings fixed), the noise-only replay (ratings respond,
skill fixed), and BOT accounts (lag without emotion).

Usage: .venv/bin/python -m scripts.paper_figures
"""
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.bootstrap import player_bootstrap
from src.data import ROOT, STREAK_CAP
from src.timescale_tools import load_test_rows

SEED = 0
OUT = os.path.join(ROOT, "paper", "figures")


def curve(df, col):
    pts = []
    for k in range(STREAK_CAP + 1):
        sel = df[col].values == k
        pt, lo, hi = player_bootstrap(df["player"].values[sel], df["resid"].values[sel], seed=SEED)
        pts.append((pt[0], lo[0], hi[0]))
    return np.array(pts)


def main():
    pred = load_test_rows()
    kf = pd.read_csv(os.path.join(ROOT, "results", "key_figure_v1.csv"))
    nr = pd.read_csv(os.path.join(ROOT, "results", "noise_replay_curves.csv"))
    bot_path = os.path.join(ROOT, "draft", "replication_2026_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    x = np.arange(STREAK_CAP + 1)
    for ax, col, label in ((axes[0], "loss_streak", "losses"), (axes[1], "win_streak", "wins")):
        null = kf[(kf["curve"] == "null 2017") & (kf["after"] == label)]
        ax.fill_between(x, null["lo"], null["hi"], color="gray", alpha=0.3, label="null: results drawn from B2, ratings fixed")
        nrr = nr[nr["after"] == label]["noise-only replay, all rows"].values
        ax.plot(x, nrr, ":", color="tab:purple", lw=2, label="noise-only replay: skill fixed, rating responds")
        for df, name, colour, style in ((pred, "players 2017, all", "tab:blue", "o-"),
                                        (pred[pred["established"]], "players 2017, established (RD < 110)", "navy", "s-")):
            c = curve(df, col)
            ax.fill_between(x, c[:, 1], c[:, 2], color=colour, alpha=0.15)
            ax.plot(x, c[:, 0], style, color=colour, ms=4, label=name)
        if os.path.exists(bot_path):
            b = pd.read_csv(bot_path)
            b = b[(b["after"] == label) & (b["curve"] == "bots, all games")]
            ax.plot(b["k"], b["mean"], "^--", color="tab:orange", label="BOT accounts, Sep 2026 test period (lag without emotion)")
        else:
            b = kf[(kf["curve"] == "BOT accounts, Oct 2026 window (placebo)") & (kf["after"] == label)]
            ax.plot(b["k"], b["mean"], "^--", color="tab:orange", label="BOT accounts, Oct 2026 window")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in x[:-1]] + ["6+"])
        ax.set_xlabel(f"Consecutive {label} before the game (same rating pool)")
        ax.set_title(f"After {label}")
        ax.set_ylim(-0.075, 0.075)
    axes[0].set_ylabel("Actual minus expected score (B2), points per game\n(0.01 ≈ 7 rating points)")
    axes[1].legend(fontsize=7, loc="upper left")
    fig.suptitle("Figure 1. Score after streaks vs three references (June–December 2017 test months, exploratory; "
                 "95% player-bootstrap bands)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_key_figure.png"), dpi=150)
    # Figure 6: the time scale in 2017 and in the September 2026 replication, humans and bots
    from src.timescale_tools import IDLE_LABELS
    c17 = pd.read_csv(os.path.join(ROOT, "draft", "timescale_v2_cells.csv"))
    c17 = c17[c17["population"] == "established"].assign(group="humans 2017, established")
    c26 = pd.read_csv(os.path.join(ROOT, "draft", "replication_2026_timescale.csv"))
    allc = pd.concat([c17, c26])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    xx = np.arange(len(IDLE_LABELS))
    for ax, nm in ((axes[0], "after 2+ losses"), (axes[1], "after 2+ wins")):
        for (g, colour, off) in (("humans 2017, established", "navy", -0.12), ("humans 2026, 20+ earlier games", "tab:green", 0.0),
                                 ("bots 2026", "tab:orange", 0.12)):
            t = allc[(allc["group"] == g) & (allc["after"] == nm)].set_index("time").reindex(IDLE_LABELS)
            ax.errorbar(xx + off, t["diff"], yerr=[t["diff"] - t["lo"], t["hi"] - t["diff"]], fmt="o-", color=colour,
                        capsize=2, ms=4, label=g)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(xx)
        ax.set_xticklabels(IDLE_LABELS, fontsize=7.5)
        ax.set_xlabel("Idle time since the previous game ended (same pool)")
        ax.set_title(f"{nm} (minus 0 of that kind)")
    axes[0].set_ylabel("Difference in residual (points per game)")
    axes[1].legend(fontsize=7.5)
    fig.suptitle("Figure 6. The time scale in 2017 and in a full 2026 month (exploratory; 95% player-bootstrap)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig6_timescale_2017_2026.png"), dpi=150)

    for src, dst in (("draft/timescale_v2.png", "fig2_timescale.png"), ("draft/form_kernel_profile.png", "fig3_form_profile.png"),
                     ("draft/residual_acf.png", "fig4_residual_acf.png"), ("draft/return_hazard.png", "fig5_return_hazard.png")):
        shutil.copy(os.path.join(ROOT, src), os.path.join(OUT, dst))
    print("figures written")


if __name__ == "__main__":
    main()
