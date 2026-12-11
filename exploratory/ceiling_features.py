"""CEIL (overnight 30 Nov 2026): game-start features for the ceiling models. EXPLORATORY (2017 dev), June-December 2017.

One row per (cohort player, game) in Blitz, Bullet, Classical, April-December 2017 (the same rows as
scripts.twoway_primary). Every feature is computable at the moment the game starts:

  d          rating gap / 400 (pre-game ratings from the dump)
  white      1 if the player has White
  pool       0 Blitz, 1 Bullet, 2 Classical
  elo        own pre-game rating
  rd         own replayed Glicko-2 RD, PRE-game, from data/rows_glicko_safe.parquet (the 23 Nov leak-fixed replay).
             The opponent RD in that file is NOT used: for opponents outside the cohort it is implied from the
             opponent's rating change in THIS game, i.e. it uses this game's result (known; leakage_check 5b).
  s{k}_r     surprise of the k-th most recent FINISHED earlier game in the pool (k = 1..K), r = score - April-only B2
  s{k}_age   clock time from that game's start to this game's start (seconds)
  n30m, n2h, n1d   games started in the pool in the last 30 min / 2 h / 1 day (strictly before this start)
  since_start      seconds since the previous game in the pool started (NaN if none)
  since_end        seconds since the most recent end among the finished earlier games looked at (NaN if none)
  n_prev     games already started in the pool since 1 April 2017
  fast, slow the two finished-games-only states, tau frozen at 30 min and 2 days (exactly the F2 inputs)
  f_<tau>    finished-games states on the fast grid (used only to re-choose F2's fast tau per origin)

"Finished" = the primary end-time rule of the paper: end = start + clock time both players used
(src.form.end_times(rule="finished")). A game enters the history only if end_j <= start_i.

shuffle=True (leakage check): the surprises are permuted at random WITHIN each player-pool before anything is built,
so lagged surprises and both states lose their time order but keep the player's mix of results.

Usage: python -m scripts.ceiling_features [--shuffle]
Writes data/overnight/ceil/features{_shuffled}.parquet (main checkout's data/, which is not in git).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from src.form import TAU_GRID_S, end_times, form_features_finished, predict_logit

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("ML4TS_DATA_ROOT", os.path.join(WT, "data"))
OUT = os.path.join(DATA, "overnight", "ceil")
POOLS = ["Blitz", "Bullet", "Classical"]
FAST = [t for t in TAU_GRID_S if t <= 2 * 3600]
K = 10
LMAX = K + 40  # look-back in games for the K most recent finished games
SEED = 0


def load_rows():
    rows = pd.read_parquet(os.path.join(DATA, "rows_cohort.parquet"),
                           columns=["player", "opponent", "game_id", "ts", "month", "pool", "is_white", "score",
                                    "diff", "elo", "p_elo"])
    ex = pd.read_parquet(os.path.join(DATA, "rows_extra.parquet"),
                         columns=["player", "game_id", "duration_s", "base_s", "inc_s", "n_ply"])
    gl = pd.read_parquet(os.path.join(DATA, "rows_glicko_safe.parquet"), columns=["player", "game_id", "rd"])
    rows = rows.merge(ex, on=["player", "game_id"], how="left", validate="one_to_one")
    rows = rows.merge(gl, on=["player", "game_id"], how="left", validate="one_to_one")
    rows = rows[rows["pool"].isin(POOLS)].sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    return rows


def build(shuffle=False):
    t0 = time.time()
    frozen = json.load(open(os.path.join(WT, "results", "prereg_frozen.json")))
    tf, tsl = frozen["tau_fast_s"], frozen["tau_slow_s"]
    rows = load_rows()
    n = len(rows)
    y = rows["score"].values.astype(float)
    pool = rows["pool"].values
    X2 = np.column_stack([rows["diff"].values / 400.0, rows["is_white"].values.astype(float)])
    r = np.zeros(n)
    for pl in POOLS:
        sel = pool == pl
        r[sel] = y[sel] - predict_logit(np.array(frozen["april_b2"][pl]), X2[sel])
    grp = pd.factorize(rows["player"] + "|" + rows["pool"])[0]
    pos = rows.groupby(grp).cumcount().values
    ts = rows["ts"].values.astype("datetime64[s]").astype(np.int64).astype(float)
    if shuffle:
        rng = np.random.default_rng(SEED)
        perm = np.lexsort((rng.random(n), grp))  # random order within each group (rows are grouped already)
        r = r[perm]
        assert np.array_equal(grp[perm], grp)
    end = end_times(ts, rows["duration_s"].values, rows["base_s"].values, rows["inc_s"].values,
                    rows["n_ply"].values, rule="finished", buffer_s=0.0)
    taus = FAST + [tsl]
    F = form_features_finished(grp, pos, ts, end, r, taus).astype(np.float32)
    print(f"states built {time.time() - t0:.0f} s", flush=True)

    # K most recent finished games
    sr = np.full((n, K), np.nan, np.float32)
    sage = np.full((n, K), np.nan, np.float32)
    since_end = np.full(n, np.nan)
    cnt = np.zeros(n, np.int16)
    max_lag_used = np.zeros(n, np.int16)
    for lag in range(1, LMAX + 1):
        i = np.arange(lag, n)
        j = i - lag
        same = grp[i] == grp[j]
        fin = same & (end[j] <= ts[i])
        ii, jj = i[fin], j[fin]
        # most recent end among finished games looked at
        e = end[jj]
        cur = since_end[ii]
        se = ts[ii] - e
        since_end[ii] = np.where(np.isnan(cur) | (se < cur), se, cur)
        take = cnt[ii] < K
        ii, jj = ii[take], jj[take]
        slot = cnt[ii]
        sr[ii, slot] = r[jj]
        sage[ii, slot] = ts[ii] - ts[jj]
        cnt[ii] += 1
        max_lag_used[ii] = lag
    # rows with fewer than K finished games inside the look-back although more earlier games exist beyond it
    short = (cnt < K) & (pos > LMAX)
    print(f"lags built {time.time() - t0:.0f} s; rows short of K within {LMAX} lags but with longer history: "
          f"{short.sum():,}", flush=True)

    # counts of games started strictly before this start, same player-pool
    key = grp.astype(np.float64) * 1e10 + ts
    assert np.all(np.diff(key) >= 0)
    left_now = np.searchsorted(key, key, side="left")
    out = {}
    for name, w in (("n30m", 1800), ("n2h", 7200), ("n1d", 86400)):
        out[name] = (left_now - np.searchsorted(key, key - w, side="left")).astype(np.int32)
    prev_start_idx = left_now - 1
    has_prev = (prev_start_idx >= 0) & (grp[np.maximum(prev_start_idx, 0)] == grp)
    since_start = np.where(has_prev, ts - ts[np.maximum(prev_start_idx, 0)], np.nan)

    df = pd.DataFrame({
        "player": rows["player"].values, "opponent": rows["opponent"].values, "game_id": rows["game_id"].values,
        "month": rows["month"].values, "pool_name": pool, "y": y.astype(np.float32),
        "p_b1": rows["p_elo"].values,
        "d": (rows["diff"].values / 400.0).astype(np.float32), "white": rows["is_white"].values.astype(np.int8),
        "pool": pd.Categorical(pool, categories=POOLS).codes.astype(np.int8),
        "elo": rows["elo"].values.astype(np.float32), "rd": rows["rd"].values.astype(np.float32),
        "n_prev": pos.astype(np.int32), "since_start": since_start.astype(np.float32),
        "since_end": since_end.astype(np.float32), **out,
        "fast": F[:, FAST.index(tf)], "slow": F[:, -1],
        "ts": ts, "grp": grp.astype(np.int32),
    })
    for jx, t in enumerate(FAST):
        df[f"f_{int(t)}"] = F[:, jx]
    for k in range(K):
        df[f"s{k + 1}_r"] = sr[:, k]
        df[f"s{k + 1}_age"] = sage[:, k]
    df["r_self"] = r.astype(np.float32)  # this game's own surprise: NEVER a feature; kept only for the leak audit
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "features_shuffled.parquet" if shuffle else "features.parquet")
    df.to_parquet(path, index=False)
    print(f"wrote {path} ({len(df):,} rows, {df.shape[1]} cols, {time.time() - t0:.0f} s)", flush=True)
    return df


if __name__ == "__main__":
    build(shuffle="--shuffle" in sys.argv)
