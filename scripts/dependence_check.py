"""Part B (feedback point 2): shared games and player dependence. The paper's main intervals, computed three ways.

A game between two cohort players appears twice (once per player), and every player's games share that player; an
opponent outside the cohort can also meet several cohort players. Three ways to get the 95% interval:
  (P) player bootstrap (what the paper used): resample cohort players; each player's rows move together.
  (T) two-way bootstrap (Owen 2007's "pigeonhole" bootstrap): give every username a random weight u ~ Poisson(1),
      whether it appears as the player or as the opponent; a row gets weight u(player) x u(opponent). A shared game's
      two rows get the same two weights, so they move together, and so do all games against the same opponent.
  (G) one row per game: for a game with two cohort players keep one of its rows (chosen by a hash of the game ID,
      fixed in advance), then the player bootstrap.
Every statistic is a ratio of weighted sums (a mean in a cell, or a difference of two such means), so all three
are computed from the same row-level table. 500 resamples, seed 0. EXPLORATORY (June-December 2017 test months).

Usage: .venv/bin/python -m scripts.dependence_check
"""
import hashlib
import os

import numpy as np
import pandas as pd

from src.data import ROOT
from src.form import logloss
from src.provenance import stamp
from src.timescale_tools import load_test_rows

SEED = 0
N_BOOT = 500


def stats_table(d):
    """List of (name, [(numerator, denominator, sign), ...]); each stat = sum of sign * (sum w*num / sum w*den)."""
    y = d["score"].values
    one = np.ones(len(d))
    ll = {m: logloss(y, d[f"p_{m}"].values) for m in ["B1", "B2", "B4", "B2refit", "form1", "form2"]}
    S = []
    for name, a, b in [("log-loss B2 − B1", "B2", "B1"), ("log-loss B4 − B2", "B4", "B2"),
                       ("log-loss F1 − B2", "form1", "B2refit"), ("log-loss F2 − B2", "form2", "B2refit"),
                       ("log-loss F2 − B4", "form2", "B4")]:
        S.append((name, [(ll[a] - ll[b], one, 1)]))
    r = d["resid"].values
    est = d["established"].values.astype(float)
    for col, word in (("loss_streak", "losses"), ("win_streak", "wins")):
        six = (d[col].values >= 6).astype(float)
        S.append((f"residual after 6+ {word}, all rows", [(six * r, six, 1)]))
        S.append((f"residual after 6+ {word}, established", [(six * est * r, six * est, 1)]))
        two, zero = (d[col].values >= 2), (d[col].values == 0)
        quick = d["idle_s"].values < 600
        slow = d["idle_s"].values >= 3600
        for tname, t in (("idle < 10 min", quick), ("idle ≥ 1 h", slow)):
            a = (two & t).astype(float) * est
            b = (zero & t).astype(float) * est
            S.append((f"2+ {word} minus 0, established, {tname}", [(a * r, a, 1), (b * r, b, -1)]))
    return S


def boot(S, ids_p, ids_o, n_ids, mode, rng):
    """Bootstrap draws of every statistic. mode 'P': weights on players only; 'T': player x opponent."""
    cols = []
    for _, comps in S:
        for num, den, _ in comps:
            cols += [num, den]
    M = np.column_stack(cols).astype(np.float64)
    point = M.sum(0)
    if mode == "P":
        # aggregate by player once, then resample players
        codes = ids_p
        agg = np.zeros((n_ids, M.shape[1]))
        np.add.at(agg, codes, M)
        players = np.unique(codes)
        agg = agg[players]
        draws = np.empty((N_BOOT, M.shape[1]))
        for i in range(N_BOOT):
            w = np.bincount(rng.integers(0, len(players), len(players)), minlength=len(players))
            draws[i] = w @ agg
    else:
        draws = np.empty((N_BOOT, M.shape[1]))
        Mf = M.astype(np.float32)
        for i in range(N_BOOT):
            u = rng.poisson(1.0, n_ids).astype(np.float32)
            draws[i] = (u[ids_p] * u[ids_o]) @ Mf
    out = []
    k = 0
    for name, comps in S:
        val_p, val_b = 0.0, np.zeros(N_BOOT)
        for num, den, sign in comps:
            val_p += sign * point[k] / point[k + 1]
            val_b += sign * draws[:, k] / draws[:, k + 1]
            k += 2
        lo, hi = np.nanpercentile(val_b, [2.5, 97.5])
        out.append((name, val_p, lo, hi))
    return out


def fe_quick_minus_slow(d, col, ids_p, ids_o, n_ids, mode, rng):
    """Within-player (fixed-effects) post-streak gap in quick (< 10 min) minus slow (> 1 h) returns, established rows
    with 0 or 2+ of the streak, as in scripts/timescale_confounds.fe_streak_by_class; weighted refit per resample."""
    m = d["established"].values & ((d[col].values == 0) | (d[col].values >= 2)) & d["idle_s"].notna().values
    idle = d["idle_s"].values[m]
    cls = np.where(idle <= 600, 0, np.where(idle <= 3600, 1, 2))  # pd.cut bins of timescale_confounds
    s = (d[col].values[m] >= 2).astype(float)
    X = np.column_stack([(cls == 1), (cls == 2)] + [(cls == c) * s for c in range(3)]).astype(float)
    y = d["resid"].values[m]
    codes = pd.factorize(ids_p[m])[0]
    n_pl = codes.max() + 1
    p_id, o_id = ids_p[m], ids_o[m]

    def fit(w):
        sw = np.bincount(codes, w, n_pl)
        ok = sw > 0
        mean = lambda v: np.where(ok, np.bincount(codes, w * v, n_pl) / np.where(ok, sw, 1), 0)[codes]
        Xd = X - np.column_stack([mean(X[:, j]) for j in range(X.shape[1])])
        yd = y - mean(y)
        A = (Xd * w[:, None]).T @ Xd
        b = (Xd * w[:, None]).T @ yd
        beta = np.linalg.solve(A, b)
        return beta[2] - beta[4]

    point = fit(np.ones(len(y)))
    draws = []
    for _ in range(N_BOOT):
        if mode == "P":
            u = np.bincount(rng.integers(0, n_pl, n_pl), minlength=n_pl).astype(float)
            w = u[codes]
        else:
            u = rng.poisson(1.0, n_ids).astype(float)
            w = u[p_id] * u[o_id]
        draws.append(fit(w))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, lo, hi


def main():
    d = load_test_rows()
    b4 = pd.read_parquet(os.path.join(ROOT, "data", "predictions_b4.parquet"), columns=["player", "game_id", "p_B4"])
    form = pd.read_parquet(os.path.join(ROOT, "data", "predictions_form.parquet"),
                           columns=["player", "game_id", "p_B2", "p_form1", "p_form2"]).rename(columns={"p_B2": "p_B2refit"})
    d = d.merge(b4, on=["player", "game_id"]).merge(form, on=["player", "game_id"])
    names = pd.Index(pd.unique(np.concatenate([d["player"].values, d["opponent"].values])))
    ids_p = names.get_indexer(d["player"].values)
    ids_o = names.get_indexer(d["opponent"].values)
    cohort = set(d["player"].unique())
    shared = d["opponent"].isin(cohort).values
    # one row per game: keep the row whose player name sorts first after hashing with the game ID
    key = np.array([hashlib.sha1((g + p).encode()).hexdigest() for g, p in zip(d["game_id"], d["player"])])
    d["_key"] = key
    keep = (d.groupby("game_id")["_key"].transform("min") == d["_key"]).values

    rng = np.random.default_rng(SEED)
    S = stats_table(d)
    resP = boot(S, ids_p, ids_o, len(names), "P", np.random.default_rng(SEED))
    resT = boot(S, ids_p, ids_o, len(names), "T", np.random.default_rng(SEED))
    dg = d[keep].reset_index(drop=True)
    Sg = stats_table(dg)
    resG = boot(Sg, names.get_indexer(dg["player"].values), names.get_indexer(dg["opponent"].values), len(names), "P",
                np.random.default_rng(SEED))
    rows = []
    for (n, p, lo, hi), (_, p2, lo2, hi2), (_, p3, lo3, hi3) in zip(resP, resT, resG):
        wP, wT, wG = hi - lo, hi2 - lo2, hi3 - lo3
        rows.append({"statistic": n, "point (all rows)": f"{p:+.5f}", "(P) player bootstrap": f"[{lo:+.5f}, {hi:+.5f}]",
                     "(T) two-way": f"[{lo2:+.5f}, {hi2:+.5f}]", "width T / P": f"{wT / wP:.2f}",
                     "(G) one row per game": f"{p3:+.5f} [{lo3:+.5f}, {hi3:+.5f}]", "width G / P": f"{wG / wP:.2f}",
                     "excludes 0: P / T / G": "/".join("yes" if (a > 0 or b < 0) else "no"
                                                     for a, b in ((lo, hi), (lo2, hi2), (lo3, hi3)))})
    for col, word in (("loss_streak", "losses"), ("win_streak", "wins")):
        pP = fe_quick_minus_slow(d, col, ids_p, ids_o, len(names), "P", np.random.default_rng(SEED))
        pT = fe_quick_minus_slow(d, col, ids_p, ids_o, len(names), "T", np.random.default_rng(SEED))
        rows.append({"statistic": f"within-player quick − slow, after 2+ {word} (fixed effects, before bias correction)",
                     "point (all rows)": f"{pP[0]:+.5f}", "(P) player bootstrap": f"[{pP[1]:+.5f}, {pP[2]:+.5f}]",
                     "(T) two-way": f"[{pT[1]:+.5f}, {pT[2]:+.5f}]", "width T / P": f"{(pT[2] - pT[1]) / (pP[2] - pP[1]):.2f}",
                     "(G) one row per game": "–", "width G / P": "–",
                     "excludes 0: P / T / G": "/".join("yes" if (a > 0 or b < 0) else "no"
                                                     for a, b in ((pP[1], pP[2]), (pT[1], pT[2]))) + "/–"})
        print(rows[-1], flush=True)
    tab = pd.DataFrame(rows)
    L = ["# Shared games and player dependence: the main intervals three ways (Part B; EXPLORATORY)", "",
         f"Test rows (June–December 2017): {len(d):,}; rows whose opponent is also a cohort player: {shared.sum():,} "
         f"({shared.mean():.2%}); distinct usernames (players and opponents): {len(names):,}. One row per game keeps "
         f"{keep.sum():,} rows.", "",
         "(P) resample cohort players; (T) two-way bootstrap, weight u(player)·u(opponent) with u ~ Poisson(1) per "
         "username; (G) one row per shared game, then (P). 95% percentile intervals, 500 resamples, seed 0.", "",
         tab.to_markdown(index=False), "", stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "draft", "dependence_check.md"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
