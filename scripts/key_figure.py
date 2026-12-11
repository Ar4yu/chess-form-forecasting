"""Batch 3: key figure v1. Actual minus expected score (B2) after 0-6 consecutive losses or wins.

Curves:
  - Lichess players, Apr-Dec 2017 cohort, test months of the rolling origins (B2 from that origin).
  - "No form, rating correct" null: results simulated from B2's own probabilities, streaks rebuilt from the
    simulated results. This is what streak selection alone (Miller-Sanjurjo-type bias) produces.
  - BOT accounts (placebo) and humans from the same Oct 2026 window, B2 refit on the window's first quarter.

Usage: .venv/bin/python -m scripts.key_figure
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.bootstrap import player_bootstrap
from src.data import ROOT, STREAK_CAP, load_games, player_rows
from src.models import PoolLogit, b2_features

SEED = 0
N_BOOT = 500
N_SIM = 20
PLACEBO_MONTH = "2026-10-part"


def streak_curve(df, streak_col, resid):
    """Mean residual and 95% player-bootstrap band at each streak length 0..6."""
    out = []
    for k in range(STREAK_CAP + 1):
        sel = df[streak_col].values == k
        if sel.sum() < 50:
            out.append((k, np.nan, np.nan, np.nan, int(sel.sum())))
            continue
        point, lo, hi = player_bootstrap(df["player"].values[sel], resid[sel], n_boot=N_BOOT, seed=SEED)
        out.append((k, point[0], lo[0], hi[0], int(sel.sum())))
    return pd.DataFrame(out, columns=["k", "mean", "lo", "hi", "n"])


def draw_rates(rows, months):
    hist = rows[rows["month"].isin(months)]
    return hist.groupby("pool")["score"].apply(lambda s: (s == 0.5).mean()).to_dict()


def simulate_null(test, draw_rate, rng):
    """Simulate each test game's score from p_B2 (no form, rating correct) and rebuild streaks.

    The streak a player carries into the test month is their observed one; inside the month it is rebuilt
    from simulated results. Returns simulated (score, loss_streak, win_streak) aligned with `test`.
    """
    t = test.sort_values(["player", "pool", "ts", "game_id"])
    key = t["player"].astype(str) + "|" + t["pool"].astype(str)
    group = pd.factorize(key)[0]
    pos = t.groupby(group).cumcount().values
    first = pos == 0
    losses = np.zeros(group.max() + 1, dtype=int)
    wins = np.zeros(group.max() + 1, dtype=int)
    losses[group[first]] = t["loss_streak"].values[first]
    wins[group[first]] = t["win_streak"].values[first]

    p = t["p_B2"].values
    d = t["pool"].map(draw_rate).fillna(0.0).values
    d = np.minimum(d, 2 * np.minimum(p, 1 - p))
    u = rng.random(len(t))
    sim = np.where(u < p - d / 2, 1.0, np.where(u < p + d / 2, 0.5, 0.0))

    sim_l = np.zeros(len(t), dtype=int)
    sim_w = np.zeros(len(t), dtype=int)
    order = np.argsort(pos, kind="stable")
    bounds = np.searchsorted(pos[order], np.arange(pos.max() + 2))
    for k in range(pos.max() + 1):
        idx = order[bounds[k]:bounds[k + 1]]
        g = group[idx]
        sim_l[idx] = np.minimum(losses[g], STREAK_CAP)
        sim_w[idx] = np.minimum(wins[g], STREAK_CAP)
        s = sim[idx]
        losses[g] = np.where(s == 0.0, losses[g] + 1, 0)
        wins[g] = np.where(s == 1.0, wins[g] + 1, 0)
    out = pd.DataFrame({"score": sim, "loss_streak": sim_l, "win_streak": sim_w, "p": p}, index=t.index)
    return out.loc[test.index]


def null_curves(pred, rows):
    rng = np.random.default_rng(SEED)
    months = sorted(pred["origin"].unique())
    curves = {"loss_streak": [], "win_streak": []}
    for r in range(N_SIM):
        sims = []
        for m in months:
            test = pred[pred["origin"] == m]
            earlier = sorted(x for x in rows["month"].unique() if x < m)
            sims.append(simulate_null(test, draw_rates(rows, earlier), rng))
        sim = pd.concat(sims)
        resid = sim["score"] - sim["p"]
        for col in curves:
            curves[col].append([resid[sim[col] == k].mean() for k in range(STREAK_CAP + 1)])
    return {c: np.array(v) for c, v in curves.items()}


def placebo_rows():
    """Humans (cohort) and BOT accounts from the Oct 2026 window; B2 fit on the first quarter in time."""
    humans = player_rows(load_games([PLACEBO_MONTH]))
    bots = player_rows(load_games([PLACEBO_MONTH], kind="bots"), who="bot")
    humans = humans[humans["pool"].isin(["Bullet", "Blitz", "Rapid", "Classical"])]
    bots = bots[bots["pool"].isin(["Bullet", "Blitz", "Rapid", "Classical"])]
    cut = humans["ts"].quantile(0.25)
    model = PoolLogit(b2_features, C=1.0, per_pool=True).fit(humans[humans["ts"] <= cut])
    humans, bots = humans[humans["ts"] > cut].copy(), bots[bots["ts"] > cut].copy()
    humans["p_B2"] = model.predict(humans)
    bots["p_B2"] = model.predict(bots)
    return humans, bots, cut


def main():
    pred = pd.read_parquet(os.path.join(ROOT, "data", "predictions.parquet"))
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"))
    resid = (pred["score"] - pred["p_B2"]).values
    null = null_curves(pred, rows)
    humans26, bots26, cut = placebo_rows()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    table = []
    for ax, col, label in ((axes[0], "loss_streak", "losses"), (axes[1], "win_streak", "wins")):
        x = np.arange(STREAK_CAP + 1)
        c17 = streak_curve(pred, col, resid)
        ax.fill_between(x, np.percentile(null[col], 2.5, axis=0), np.percentile(null[col], 97.5, axis=0),
                        color="gray", alpha=0.3, label="null: no form, rating correct (20 sims)")
        ax.plot(x, null[col].mean(0), color="gray", lw=1)
        ax.fill_between(x, c17["lo"], c17["hi"], color="tab:blue", alpha=0.2)
        ax.plot(x, c17["mean"], "o-", color="tab:blue", label="players, Apr-Dec 2017 test months")
        for df, name, colour, style in ((humans26, "players, Oct 2026 window", "tab:green", "s--"),
                                        (bots26, "BOT accounts, Oct 2026 window (placebo)", "tab:orange", "^-")):
            c = streak_curve(df, col, (df["score"] - df["p_B2"]).values)
            ax.fill_between(x, c["lo"], c["hi"], color=colour, alpha=0.15)
            ax.plot(x, c["mean"], style, color=colour, label=name)
            for _, rr in c.iterrows():
                table.append({"curve": name, "after": label, **rr.to_dict()})
        for _, rr in c17.iterrows():
            table.append({"curve": "players 2017", "after": label, **rr.to_dict()})
        for k in x:
            table.append({"curve": "null 2017", "after": label, "k": k, "mean": null[col].mean(0)[k],
                          "lo": np.percentile(null[col][:, k], 2.5), "hi": np.percentile(null[col][:, k], 97.5)})
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in x[:-1]] + ["6+"])
        ax.set_xlabel(f"Consecutive {label} immediately before the game (same rating pool)")
        ax.set_title(f"After {label}")
    axes[0].set_ylabel("Actual minus expected score (B2), points per game")
    axes[1].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Key figure v1: does the result after a streak differ from what the rating predicts? "
                 "(95% player-bootstrap bands)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "key_figure_v1.png"), dpi=150)
    pd.DataFrame(table).to_csv(os.path.join(ROOT, "results", "key_figure_v1.csv"), index=False)
    print(f"placebo window: B2 fit on games up to {cut}; humans rows {len(humans26):,}, bot rows {len(bots26):,}, "
          f"bots {bots26['player'].nunique():,}")
    print(pd.DataFrame(table).to_string())


if __name__ == "__main__":
    main()
