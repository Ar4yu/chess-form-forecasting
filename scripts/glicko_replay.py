"""Batch 6: replay Glicko-2 to recover rating deviation (RD), then baseline B4 and the key figure with RD.

Usage: .venv/bin/python -m scripts.glicko_replay

How it works:
  - All cohort rows are processed in time order. Each (player, pool) keeps a state: rating, RD, volatility,
    time of last game. The state starts at the player's first game in the pool: rating = the dump's
    pre-game rating, RD = a fixed prior START_RD = 350 (Lichess's starting RD; nearly all inferred first-game
    RDs sit at 347-352). Fixed 23 Nov 2026: it used to be the RD implied by that same game's rating change,
    which depends on the game's result (a leak; RESEARCH_BACKGROUND_2026-11-23.md 1.2.1).
  - (Both fixes apply only with replay(..., safe=True), which main() uses. See replay's docstring.)
  - For a game between two cohort players, both rows read the opponent's PRE-game state (snapshot taken before
    either row of the game is updated). Fixed 23 Nov 2026; it used to read the first row's post-game state (1.2.2).
  - Before each game, RD grows with the days since the player's last game (Lichess's live deviation).
  - Opponent RD: the opponent's replayed RD if they are in the cohort; otherwise the RD implied by the
    opponent's own rating change in this game (src.glicko2.implied_rd), falling back to the pool's April median.
  - April and May are warm-up. B4 and the figure use June to December only.
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import glicko2 as G
from src.bootstrap import player_bootstrap
from src.data import ROOT, STREAK_CAP
from src.models import PoolLogit, log_loss_rows, brier_rows, select_and_fit

WARMUP = ["2017-04", "2017-05"]
SEED = 0
START_RD = 350.0  # fixed prior for a (player, pool) never seen before; uses nothing from the game


def replay(rows, safe=False):
    """safe=True: fixed START_RD for unseen players and pre-game opponent snapshots (the 23 Nov 2026 fix).
    safe=False keeps the original behaviour byte-for-byte, because scripts/final_test.py imports this function
    and PREREG froze that code. Switching final_test to safe=True needs a PREREG amendment (his approval)."""
    r = rows.sort_values(["ts", "game_id", "player"]).reset_index(drop=True)
    cohort = set(r["player"].unique())
    # fallback opponent RD: pool median of implied RDs in April (warm-up only)
    april = r[r["month"] == "2017-04"]
    fallback = {}
    for pool, part in april.groupby("pool"):
        vals = [G.implied_rd(c, 1 - s, -d) for c, s, d in
                zip(part["opp_rating_change"], part["score"], part["diff"])]
        vals = [v for v in vals if v is not None]
        fallback[pool] = float(np.median(vals)) if vals else 100.0

    state = {}
    n = len(r)
    rd_pre = np.zeros(n)
    rd_opp = np.zeros(n)
    replay_rating = np.zeros(n)
    replay_change = np.zeros(n)
    opp_source = np.empty(n, dtype=object)
    ts = r["ts"].values.astype("datetime64[s]").astype(np.int64)
    cur_game, pre_game = None, {}  # pre-game snapshots of every state touched by the current game
    for i, row in enumerate(r.itertuples(index=False)):
        if row.game_id != cur_game:
            cur_game, pre_game = row.game_id, {}
        key = (row.player, row.pool)
        if key not in state:
            if safe:
                state[key] = [row.elo, START_RD, G.DEFAULT_VOL, ts[i]]
            else:  # original (leaky): RD implied by this same game's rating change
                first_rd = G.implied_rd(row.rating_change, row.score, row.diff)
                state[key] = [row.elo, first_rd if first_rd else 150.0, G.DEFAULT_VOL, ts[i]]
        if safe:
            pre_game.setdefault(key, list(state[key]))
            rating, rd, vol, last = pre_game[key]
        else:
            rating, rd, vol, last = state[key]
        rd = G.inflate_rd(rd, vol, (ts[i] - last) / 86400.0)

        okey = (row.opponent, row.pool)
        if row.opponent in cohort and okey in state:
            o = pre_game.setdefault(okey, list(state[okey])) if safe else state[okey]
            orid = G.inflate_rd(o[1], o[2], (ts[i] - o[3]) / 86400.0)
            opp_source[i] = "replayed"
        else:
            orid = G.implied_rd(row.opp_rating_change, 1 - row.score, -row.diff, opp_rd=rd)
            opp_source[i] = "implied"
            if orid is None:
                orid = fallback.get(row.pool, 100.0)
                opp_source[i] = "pool median"

        rd_pre[i], rd_opp[i], replay_rating[i] = rd, orid, rating
        new_r, new_rd, new_vol = G.update(rating, rd, vol, [(row.opp_elo, orid, row.score)])
        # the per-game change uses the dump's ratings, to compare with the dump's change
        dump_based, _, _ = G.update(row.elo, rd, vol, [(row.opp_elo, orid, row.score)])
        replay_change[i] = dump_based - row.elo
        state[key] = [new_r, new_rd, new_vol, ts[i]]

    r["rd"] = rd_pre
    r["opp_rd"] = rd_opp
    r["replay_rating"] = replay_rating
    r["replay_change"] = replay_change
    r["opp_rd_source"] = opp_source
    return r


def b4_features(df):
    """B2 with the rating difference shrunk by Glicko's g() of the combined RD."""
    rd = np.sqrt(df["rd"].values ** 2 + df["opp_rd"].values ** 2)
    gg = 1.0 / np.sqrt(1.0 + 3.0 * G.Q ** 2 * rd ** 2 / math.pi ** 2)
    return np.column_stack([gg * df["diff"].values / 400.0, df["is_white"].values])


def main():
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"))
    r = replay(rows, safe=True)
    # new file names: the old rows_glicko.parquet / predictions_b4.parquet stay on disk unchanged (other scripts read them)
    r.to_parquet(os.path.join(ROOT, "data", "rows_glicko_safe.parquet"))
    out = ["# Glicko-2 replay (batch 6, for the 16 Nov draft)", ""]

    # sanity: replayed vs dump
    ok = r["rating_change"].notna()
    study = r[~r["month"].isin(WARMUP)]
    corr_change = np.corrcoef(r.loc[ok, "replay_change"], r.loc[ok, "rating_change"])[0, 1]
    med_change = np.median(np.abs(r.loc[ok, "replay_change"] - r.loc[ok, "rating_change"]))
    corr_rating = np.corrcoef(study["replay_rating"], study["elo"])[0, 1]
    med_rating = np.median(np.abs(study["replay_rating"] - study["elo"]))
    out += ["## Sanity check against the dump", "",
            f"- Per-game rating change, replay (dump ratings + replayed RD) vs dump: correlation {corr_change:.3f}, "
            f"median absolute gap {med_change:.2f} points ({ok.sum():,} rows).",
            f"- Chained replayed rating vs dump rating, June-December: correlation {corr_rating:.4f}, "
            f"median absolute gap {med_rating:.1f} points.",
            f"- Opponent RD source: " + ", ".join(f"{k} {v:.1%}" for k, v in
                                                  r["opp_rd_source"].value_counts(normalize=True).items()) + ".",
            f"- Replayed pre-game RD, June-December: median {study['rd'].median():.0f}, "
            f"90th percentile {study['rd'].quantile(0.9):.0f}.", ""]

    # B4 on the same rolling origins as B2 (June-December), compared with B2 on identical rows
    pred = pd.read_parquet(os.path.join(ROOT, "data", "predictions.parquet"))
    keyed = r.set_index(["player", "game_id"])[["rd", "opp_rd"]]
    months = sorted(r["month"].unique())
    res = []
    preds = []
    for t in range(2, len(months)):
        test_m, valid_m, train_ms = months[t], months[t - 1], months[:t - 1]
        tr, va = r[r["month"].isin(train_ms)], r[r["month"] == valid_m]
        te = pred[pred["origin"] == test_m].join(keyed, on=["player", "game_id"])
        m4, s4 = select_and_fit(b4_features, tr, va)
        te["p_B4"] = m4.predict(te)
        preds.append(te)
        ll = np.column_stack([log_loss_rows(te["score"].values, te[f"p_{m}"].values) for m in ("B2", "B4")])
        ll = np.column_stack([ll, ll[:, 1] - ll[:, 0]])
        p, lo, hi = player_bootstrap(te["player"].values, ll, 500, SEED)
        res.append((test_m, *[f"{p[j]:.4f} [{lo[j]:.4f}, {hi[j]:.4f}]" for j in range(3)]))
    allp = pd.concat(preds)
    ll = np.column_stack([log_loss_rows(allp["score"].values, allp[f"p_{m}"].values) for m in ("B2", "B4")])
    ll = np.column_stack([ll, ll[:, 1] - ll[:, 0]])
    p, lo, hi = player_bootstrap(allp["player"].values, ll, 500, SEED)
    res.append(("pooled", *[f"{p[j]:.5f} [{lo[j]:.5f}, {hi[j]:.5f}]" for j in range(3)]))
    out += ["## B4: logistic on g(combined RD) x rating difference, plus colour (log-loss, 95% player bootstrap)", "",
            "| test month | B2 | B4 | B4 minus B2 |", "|---|---|---|---|"]
    out += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in res]
    allp.to_parquet(os.path.join(ROOT, "data", "predictions_b4_safe.parquet"))

    # the test: does the streak residual shrink when the expectation uses RD?
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    out += ["", "## Streak residual with B2 vs B4", ""]
    for ax, col, label in ((axes[0], "loss_streak", "losses"), (axes[1], "win_streak", "wins")):
        tab = []
        for m, colour in (("B2", "tab:blue"), ("B4", "tab:purple")):
            resid = (allp["score"] - allp[f"p_{m}"]).values
            pts = []
            for k in range(STREAK_CAP + 1):
                sel = allp[col].values == k
                pp, l, h = player_bootstrap(allp["player"].values[sel], resid[sel], 500, SEED)
                pts.append((m, k, pp[0], l[0], h[0], int(sel.sum())))
            pts = pd.DataFrame(pts, columns=["model", "k", "mean", "lo", "hi", "n"])
            ax.fill_between(pts["k"], pts["lo"], pts["hi"], color=colour, alpha=0.2)
            ax.plot(pts["k"], pts["mean"], "o-", color=colour,
                    label=f"expected score from {m}" + (" (uses RD)" if m == "B4" else ""))
            tab.append(pts)
        out += [f"After {label}:", "", pd.concat(tab).to_markdown(index=False, floatfmt=".4f"), ""]
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(STREAK_CAP + 1))
        ax.set_xlabel(f"Consecutive {label} before the game (same pool)")
        ax.set_title(f"After {label}")
    axes[0].set_ylabel("Actual minus expected score")
    axes[1].legend(fontsize=8)
    fig.suptitle("Key figure with rating uncertainty: B2 (no RD) vs B4 (replayed Glicko-2 RD), Jun-Dec 2017", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "draft", "key_figure_glicko_safe.png"), dpi=150)
    with open(os.path.join(ROOT, "draft", "glicko2_safe.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
