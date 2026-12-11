"""Part B: the September 2026 replication's headline intervals, player bootstrap vs two-way (player x opponent).

Rebuilds the 2026 rows exactly as scripts/replicate_2026.py does (same functions), then recomputes, both ways:
the residual after 6+ losses / 6+ wins (humans; all bots; bot-vs-bot games, which appear twice, once per bot),
and the frozen-tau two-kernel model's log-loss gain over B2 (humans). 500 resamples, seed 0. EXPLORATORY.

Usage: .venv/bin/python -m scripts.dependence_2026
"""
import os

import numpy as np
import pandas as pd

from scripts.replicate_2026 import POOLS, TRAIN_END, fit_b2_and_form, load, with_extras
from src.bootstrap import player_bootstrap, twoway_bootstrap
from src.data import ROOT, player_rows
from src.form import logloss
from src.provenance import stamp

SEED = 0


def cell(df, col, k=6):
    return df[df[col] >= k]


def main():
    hg = load("games")
    bg = load("bots")
    humans = with_extras(player_rows(hg.drop(columns=["clk"]))
                         .pipe(lambda r: r[r["pool"].isin(POOLS)]), hg)
    bots = with_extras(player_rows(bg.drop(columns=["clk", "eval"]), who="bot")
                       .pipe(lambda r: r[r["pool"].isin(POOLS)]), bg)
    humans, _ = fit_b2_and_form(humans)
    bots, _ = fit_b2_and_form(bots)
    th = humans[(humans["ts"] >= TRAIN_END) & humans["p_B2"].notna()].copy()
    tb = bots[(bots["ts"] >= TRAIN_END) & bots["p_B2"].notna()].copy()
    for t in (th, tb):
        t["resid"] = t["score"] - t["p_B2"]
    bb = tb[tb["opp_is_bot"]]
    rows = []
    for name, df in (("humans", th), ("bots, all games", tb), ("bots, bot-vs-bot", bb)):
        for col, word in (("loss_streak", "6+ losses"), ("win_streak", "6+ wins")):
            c = cell(df, col)
            p, lo, hi = player_bootstrap(c["player"].values, c["resid"].values, seed=SEED)
            p2, lo2, hi2, _ = twoway_bootstrap(c["player"].values, c["opponent"].values, c["resid"].values, seed=SEED)
            rows.append({"statistic": f"{name}: residual after {word}", "rows": f"{len(c):,}", "point": f"{p[0]:+.4f}",
                         "(P) player": f"[{lo[0]:+.4f}, {hi[0]:+.4f}]", "(T) two-way": f"[{lo2[0]:+.4f}, {hi2[0]:+.4f}]",
                         "width T / P": f"{(hi2[0] - lo2[0]) / (hi[0] - lo[0]):.2f}"})
    ok = th["p_form"].notna().values
    d = (logloss(th["score"].values, th["p_form"].values) - logloss(th["score"].values, th["p_B2"].values))[ok]
    p, lo, hi = player_bootstrap(th["player"].values[ok], d, seed=SEED)
    p2, lo2, hi2, _ = twoway_bootstrap(th["player"].values[ok], th["opponent"].values[ok], d, seed=SEED)
    rows.append({"statistic": "humans: two-kernel (frozen τ) minus B2, log-loss", "rows": f"{ok.sum():,}",
                 "point": f"{p[0]:+.5f}", "(P) player": f"[{lo[0]:+.5f}, {hi[0]:+.5f}]",
                 "(T) two-way": f"[{lo2[0]:+.5f}, {hi2[0]:+.5f}]", "width T / P": f"{(hi2[0] - lo2[0]) / (hi[0] - lo[0]):.2f}"})
    L = ["# September 2026: headline intervals, player bootstrap vs two-way (Part B; EXPLORATORY)", "",
         "Rows rebuilt with the functions of `scripts/replicate_2026.py`. Bot-vs-bot games appear twice (once per bot); "
         "the two-way bootstrap gives both rows the same two weights.", "",
         pd.DataFrame(rows).to_markdown(index=False), "", stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "draft", "dependence_2026.md"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
