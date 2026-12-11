"""REP: the shared evaluation for every overnight experiment (EXPLORATORY, 2017 dev).

Same protocol as the paper and the opponent-form run:
  * Baselines are the paper's F2 ("F2all": rating logistic + own fast/slow states, refitted per pool on all earlier
    months) and F2 + opponent form ("F2all+opp"), taken as the out-of-sample predictions written by the 2 Dec run
    (data/overnight/opp_all/expand_rows.parquet, every cohort row June-December 2017).
  * New features enter as extra terms on top of a FIXED offset = logit(baseline prediction), fitted per pool by
    Newton/IRLS (scripts.opp_common.fit_logit_offset, tiny ridge) on all earlier months in the fit window only,
    then scored once on the test month (rolling origins).
  * Blocks are nested: model j = baseline + blocks 1..j, so each step's added gain is model j minus model j-1.
  * Log loss per player-game, reported x10^-4 nats; negative = the new model is better.
  * Intervals: two-way player x opponent Poisson bootstrap (scripts.opp_common.twoway_draws, Mode T of
    scripts/twoway_primary.py), 1,000 resamples pooled and per month, seed 0.
"""
import os

import numpy as np
import pandas as pd

from exploratory.opp_common import fit_logit_offset, fmt, predict_offset, twoway_draws
from src.form import logloss

POOLS = ["Blitz", "Bullet", "Classical"]
EXPAND = os.path.join(os.environ.get("ML4TS_DATA_ROOT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")), "overnight", "opp_all", "expand_rows.parquet")


def load_base(months=None):
    cols = ["player", "opponent", "game_id", "month", "pool", "y", "p_F2all", "p_F2all+opp", "p_B2all", "opp_nprev",
            "own_f", "own_s", "opp_f", "opp_s"]
    d = pd.read_parquet(EXPAND, columns=cols)
    assert not d["month"].isin(["2018-01", "2018-02"]).any()
    if months is not None:
        d = d[d["month"].isin(months)].reset_index(drop=True)
    return d


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def standardise(X, fit_mask):
    mu = np.nanmean(X[fit_mask], 0)
    sd = np.nanstd(X[fit_mask], 0)
    sd[sd == 0] = 1
    return np.nan_to_num((X - mu) / sd)


def rolling_fit(d, blocks, tests, fit_from, base_cols=("p_F2all", "p_F2all+opp"), ridge=1e-4):
    """d: rows with y, month, pool and the feature columns. blocks: list of (name, [columns]).
    Returns dict base -> list of prediction arrays (index 0 = baseline itself, j = baseline + blocks[:j]),
    and a coefficient table."""
    y = d["y"].values.astype(float)
    month, pool = d["month"].values, d["pool"].values
    out, coefs = {}, []
    for bc in base_cols:
        off_all = logit(d[bc].values)
        preds = [d[bc].values.copy()] + [np.full(len(d), np.nan) for _ in blocks]
        for m in tests:
            fitm = (month >= fit_from) & (month < m)
            for pl in POOLS:
                f, q = fitm & (pool == pl), (month == m) & (pool == pl)
                if q.sum() == 0:
                    continue
                cols = []
                for j, (bn, bcols) in enumerate(blocks):
                    cols = cols + list(bcols)
                    X = d[cols].values.astype(float)
                    # standardise on the fit rows only (no test information)
                    mu = np.nanmean(X[f], 0)
                    sd = np.nanstd(X[f], 0)
                    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
                    Z = np.nan_to_num((X - mu) / sd)
                    b = fit_logit_offset(Z[f], y[f], off_all[f], ridge=ridge)
                    preds[j + 1][q] = predict_offset(b, Z[q], off_all[q])
                    coefs.append({"base": bc, "origin": m, "pool": pl, "model": bn, "n_fit": int(f.sum()),
                                  **{c: b[k + 1] / sd[k] for k, c in enumerate(cols)}})
        out[bc] = preds
    return out, pd.DataFrame(coefs)


def gains_table(d, preds, blocks, tests, n_boot=1000, seed=0, label_base="F2", group_from=None, group_label=None):
    """Added gain of each block (model j minus model j-1) and cumulative (model j minus baseline), pooled with
    two-way intervals, plus per-month and per-pool two-way intervals for each step."""
    te = d["month"].isin(tests).values
    y = d["y"].values[te]
    L = [logloss(y, p[te]) for p in preds]
    names = ["baseline"] + [b[0] for b in blocks]
    V = np.column_stack([L[j] - L[j - 1] for j in range(1, len(L))] + [L[-1] - L[0]])
    labs = [f"+ {names[j]} (vs previous step)" for j in range(1, len(L))] + ["all blocks vs baseline"]
    if group_from is not None:  # e.g. all opening blocks together, on top of the non-opening controls
        V = np.column_stack([V, L[-1] - L[group_from]])
        labs.append(group_label or f"blocks after step {group_from} together")
    pl, op = d["player"].values[te], d["opponent"].values[te]
    dr = twoway_draws(pl, op, V, n_boot=n_boot, seed=seed)
    rows = [{"step": labs[j], "pooled ×10⁻⁴ [95% two-way]": fmt(V[:, j].mean(), dr[:, j])} for j in range(V.shape[1])]
    mon = d["month"].values[te]
    poo = d["pool"].values[te]
    per = []
    for kind, keyv, vals in (("month", mon, tests), ("pool", poo, POOLS)):
        for v in vals:
            s = keyv == v
            if s.sum() == 0:
                continue
            ds = twoway_draws(pl[s], op[s], V[s], n_boot=max(200, n_boot // 5), seed=seed)
            per.append({"by": kind, "value": v, "rows": f"{s.sum():,}",
                        **{labs[j]: fmt(V[s, j].mean(), ds[:, j]) for j in range(V.shape[1])}})
    return pd.DataFrame(rows), pd.DataFrame(per), V, dr
