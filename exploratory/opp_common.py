"""Shared helpers for the OPP overnight run (opponent form). EXPLORATORY (2017 dev), June-December 2017 only.

Same pipeline as scripts.twoway_primary: rows_cohort + rows_extra, pools Blitz/Bullet/Classical, surprises from the
April-fit B2 (results/prereg_frozen.json), finished-games-only state with the primary end rule (start + clock used),
tau frozen at 30 min and 2 days. Big data is read from the main checkout's data/ (not in git).
"""
import json
import os

import numpy as np
import pandas as pd

from src.form import end_times, form_features_finished, logloss, predict_logit

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("ML4TS_DATA_ROOT", os.path.join(REPO, "data"))
OUT = os.path.join(DATA, "overnight", "opp")
WT = REPO
POOLS = ["Blitz", "Bullet", "Classical"]
MONTHS = ["2017-04", "2017-05", "2017-06", "2017-07", "2017-08", "2017-09", "2017-10", "2017-11", "2017-12"]
ORIGINS = MONTHS[2:]
FORBIDDEN = ("2018-01", "2018-02")


def frozen():
    return json.load(open(os.path.join(WT, "results", "prereg_frozen.json")))


def surprises(y, diff, is_white, pool, fz):
    X2 = np.column_stack([np.asarray(diff, float) / 400.0, np.asarray(is_white, float)])
    r = np.zeros(len(y))
    for pl in POOLS:
        sel = pool == pl
        r[sel] = y[sel] - predict_logit(np.array(fz["april_b2"][pl]), X2[sel])
    return r


def states(player, pool, ts_s, dur_s, r, taus):
    """Finished-games-only state for rows already sorted by player, pool, ts, game_id."""
    grp = pd.factorize(pd.Series(player).astype(str) + "|" + pd.Series(pool).astype(str))[0]
    pos = pd.Series(grp).groupby(grp).cumcount().values
    end = end_times(ts_s, dur_s, rule="finished")
    return form_features_finished(grp, pos, ts_s, end, r, taus).astype(np.float64), grp, end


def load_cohort():
    rows = pd.read_parquet(os.path.join(DATA, "rows_cohort.parquet"),
                           columns=["player", "opponent", "game_id", "ts", "month", "pool", "is_white", "score", "diff",
                                    "elo", "opp_elo"])
    assert not rows["month"].isin(FORBIDDEN).any()
    ex = pd.read_parquet(os.path.join(DATA, "rows_extra.parquet"), columns=["player", "game_id", "duration_s"])
    rows = rows.merge(ex, on=["player", "game_id"], how="left", validate="one_to_one")
    rows = rows[rows["pool"].isin(POOLS)].sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    fz = frozen()
    taus = [fz["tau_fast_s"], fz["tau_slow_s"]]
    y = rows["score"].values.astype(float)
    rows["r"] = surprises(y, rows["diff"].values, rows["is_white"].values, rows["pool"].values, fz)
    rows["ts_s"] = rows["ts"].values.astype("datetime64[s]").astype(np.int64).astype(float)
    F, _, end = states(rows["player"].values, rows["pool"].values, rows["ts_s"].values, rows["duration_s"].values,
                       rows["r"].values, taus)
    rows["own_f"], rows["own_s"], rows["end_s"] = F[:, 0], F[:, 1], end
    return rows


def fit_logit_offset(X, y, off, iters=30, ridge=1e-4):
    """src.form.fit_logit with a fixed offset in the linear predictor (same Newton steps and tiny ridge)."""
    Xi = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(Xi.shape[1])
    n = len(y)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(off + Xi @ b)))
        grad = Xi.T @ (y - p) / n - ridge * b
        H = (Xi * (p * (1 - p))[:, None]).T @ Xi / n + ridge * np.eye(len(b))
        step = np.linalg.solve(H, grad)
        b += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return b


def predict_offset(b, X, off):
    return 1 / (1 + np.exp(-(off + b[0] + X @ b[1:])))


def twoway_draws(players, opponents, V, n_boot=1000, seed=0):
    """Mode T of scripts.twoway_primary / src.bootstrap.twoway_bootstrap: one Poisson(1) weight per username,
    row weight u(player) u(opponent). Returns the draws (n_boot x k)."""
    names, inv = np.unique(np.concatenate([np.asarray(players), np.asarray(opponents)]), return_inverse=True)
    p_id, o_id = inv[:len(V)], inv[len(V):]
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, V.shape[1]))
    for b in range(n_boot):
        u = rng.poisson(1.0, len(names)).astype(float)
        w = u[p_id] * u[o_id]
        draws[b] = (w @ V) / w.sum()
    return draws


def fmt(pt, d, scale=1e4):
    lo, hi = np.percentile(d, [2.5, 97.5])
    return f"{pt * scale:+.2f} [{lo * scale:+.2f}, {hi * scale:+.2f}]"
