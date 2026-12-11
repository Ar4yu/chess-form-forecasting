"""Batch 5 check: does the chance that a game was analysed on Lichess (has [%eval] in the dump) depend on the
player's streak state before the game, not only on the game's own result?

If streak games were analysed more or less often, the dump-eval accuracy curves would be selected samples.
Population: established players, June-December 2017 test months. 95% player-bootstrap intervals.

Usage: .venv/bin/python -m scripts.eval_selection
"""
import os

import numpy as np
import pandas as pd

from src.bootstrap import player_bootstrap
from src.data import ROOT
from src.provenance import stamp
from src.timescale_tools import load_test_rows

SEED = 0


def main():
    d = load_test_rows()
    d = d[d["established"]].copy()
    d["signed"] = d["win_streak"].astype(int) - d["loss_streak"].astype(int)
    d["speed"] = np.select([d["idle_s"] < 600, d["idle_s"] > 3600], ["quick (<10 min)", "slow (>1 h)"], "10-60 min")
    rows = []
    for (res, k), g in d.groupby([d["score"], d["signed"]]):
        pt, lo, hi = player_bootstrap(g["player"].values, g["has_eval"].astype(float).values, seed=SEED)
        rows.append({"this game's result": {1.0: "win", 0.5: "draw", 0.0: "loss"}[res], "streak before (− = losses)": k,
                     "share analysed": f"{pt[0]:.2%} [{lo[0]:.2%}, {hi[0]:.2%}]", "rows": len(g)})
    tab = pd.DataFrame(rows)
    piv = tab[tab["this game's result"] != "draw"].pivot(index="streak before (− = losses)", columns="this game's result", values="share analysed")
    sp = []
    for (state, speed), g in d.assign(state=np.select([d["loss_streak"] >= 3, d["win_streak"] >= 3,
                                                       (d["loss_streak"] <= 1) & (d["win_streak"] <= 1)],
                                                      ["3+ losses", "3+ wins", "neutral"], "other")).groupby(["state", "speed"]):
        if state == "other":
            continue
        pt, lo, hi = player_bootstrap(g["player"].values, g["has_eval"].astype(float).values, seed=SEED)
        sp.append({"state": state, "idle": speed, "share analysed": f"{pt[0]:.2%} [{lo[0]:.2%}, {hi[0]:.2%}]", "rows": len(g)})
    L = ["# Is the Lichess-analysed subset selected by streak state? (batch 5, EXPLORATORY)", "",
         f"Established players, June–December 2017: {d['has_eval'].mean():.2%} of {len(d):,} rows have evaluations in the dump.", "",
         "## Share analysed, by the streak before the game and this game's result", "",
         piv.to_markdown(), "",
         "## Share analysed, by the batch-5 strata (streak state × idle time)", "",
         pd.DataFrame(sp).to_markdown(index=False), "", stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "draft", "eval_selection.md"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
