"""Simulated players with known truth: what does the key-figure curve look like with rating lag only,
and with rating lag plus a form (tilt) state?

Each simulated player has a true skill that follows a random walk (sd `drift` rating points per active day),
is rated by Lichess's Glicko-2 (src/glicko2.py), and plays opponents whose rating is close to theirs.
  - "lag only": results depend on true skill only. Any streak pattern comes from the rating trailing the skill.
  - "lag + form": after each loss, a form state drops by `kick` points and decays by `rho` per game
    (and is reset between sessions). Results depend on true skill + form.
The residual is the actual score minus a logistic recalibration of the rating difference fit on the first half of
the simulated games (the same idea as baseline B2). Curves are averaged over seeds 0..N_SEEDS-1.

Usage: .venv/bin/python -m scripts.simulate_lag
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import glicko2 as G
from src.data import ROOT, STREAK_CAP, add_history
from src.models import PoolLogit, b2_features

N_PLAYERS = 1500
DAYS = 120
P_ACTIVE = 0.35
GAMES_PER_SESSION = 6
OPP_SD = 110          # sd of opponent rating minus player rating (set from data below if available)
DRAW_RATE = 0.04
N_SEEDS = 3
SCENARIOS = [  # name, daily skill drift sd, form kick after a loss, form decay per game
    ("no lag, no form (drift 0)", 0.0, 0.0, 0.0),
    ("lag only, drift 5/day", 5.0, 0.0, 0.0),
    ("lag only, drift 15/day", 15.0, 0.0, 0.0),
    ("lag + form, drift 5/day, kick 30, rho 0.7", 5.0, 30.0, 0.7),
]


def simulate(drift, kick, rho, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(N_PLAYERS):
        skill = rng.normal(1500, 300)
        rating, rd, vol = 1500.0, 500.0, G.DEFAULT_VOL
        last_day = 0
        for day in range(DAYS):
            skill += rng.normal(0, drift)
            if rng.random() > P_ACTIVE:
                continue
            rd = G.inflate_rd(rd, vol, day - last_day)
            last_day = day
            form = 0.0
            for k in range(rng.poisson(GAMES_PER_SESSION)):
                opp_rating = rating + rng.normal(0, OPP_SD)
                opp_skill = opp_rating + rng.normal(0, 60)
                p_win = 1 / (1 + 10 ** (-(skill + form - opp_skill) / 400))
                u = rng.random()
                s = 1.0 if u < p_win - DRAW_RATE / 2 else (0.5 if u < p_win + DRAW_RATE / 2 else 0.0)
                rows.append((f"p{p}", day, k, rating, opp_rating, s, k % 2))
                rating, rd, vol = G.update(rating, rd, vol, [(opp_rating, 60.0, s)])
                form = rho * form - (kick if s == 0.0 else 0.0)
    df = pd.DataFrame(rows, columns=["player", "day", "k", "elo", "opp_elo", "score", "is_white"])
    df["ts"] = pd.to_datetime("2017-01-01") + pd.to_timedelta(df["day"], "D") + pd.to_timedelta(df["k"] * 5, "min")
    df["game_id"] = np.arange(len(df)).astype(str)
    df["pool"] = "Sim"
    df["diff"] = df["elo"] - df["opp_elo"]
    df["p_elo"] = 1 / (1 + 10 ** (-df["diff"] / 400))
    return add_history(df)


def curve(df):
    df = df[df["day"] >= 30]  # skip the provisional period
    half = df["day"] < df["day"].median()
    model = PoolLogit(b2_features, C=1.0, per_pool=False).fit(df[half])
    test = df[~half].copy()
    resid = test["score"] - model.predict(test)
    out = {}
    for col in ("loss_streak", "win_streak"):
        out[col] = [resid[test[col] == k].mean() for k in range(STREAK_CAP + 1)]
    return out


def main():
    results = []
    for name, drift, kick, rho in SCENARIOS:
        per_seed = [curve(simulate(drift, kick, rho, seed)) for seed in range(N_SEEDS)]
        for col in ("loss_streak", "win_streak"):
            arr = np.array([c[col] for c in per_seed])
            for k in range(STREAK_CAP + 1):
                results.append({"scenario": name, "after": col, "k": k, "mean": arr[:, k].mean(),
                                "min_seed": arr[:, k].min(), "max_seed": arr[:, k].max()})
        print("done", name, flush=True)
    res = pd.DataFrame(results)
    res.to_csv(os.path.join(ROOT, "draft", "simulated_lag_curves.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, col, label in ((axes[0], "loss_streak", "losses"), (axes[1], "win_streak", "wins")):
        for name, _, _, _ in SCENARIOS:
            d = res[(res["scenario"] == name) & (res["after"] == col)]
            ax.plot(d["k"], d["mean"], "o-", label=name)
            ax.fill_between(d["k"], d["min_seed"], d["max_seed"], alpha=0.15)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(STREAK_CAP + 1))
        ax.set_xlabel(f"Consecutive {label} before the game")
        ax.set_title(f"After {label} (simulated, known truth)")
    axes[0].set_ylabel("Actual minus expected score (recalibrated rating)")
    axes[1].legend(fontsize=7.5)
    fig.suptitle(f"Simulation: {N_PLAYERS} players x {DAYS} days, Lichess Glicko-2, {N_SEEDS} seeds "
                 "(band = range over seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "draft", "simulated_lag.png"), dpi=150)
    print(res.pivot_table(index=["after", "k"], columns="scenario", values="mean").round(4).to_string())


if __name__ == "__main__":
    main()
