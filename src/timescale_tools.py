"""Shared pieces for the time-scale analyses: loading test rows with extras, time bins, and the streak contrast."""
import os

import numpy as np
import pandas as pd

from src.bootstrap import player_bootstrap_diff
from src.data import ROOT

# Idle time = this game's start minus the previous game's estimated end (same player, same pool).
IDLE_BINS = [-np.inf, 30, 120, 600, 3600, 12 * 3600, 3 * 86400, np.inf]
IDLE_LABELS = ["<30 s", "30 s-2 min", "2-10 min", "10-60 min", "1-12 h", "12 h-3 d", ">3 d"]


def load_test_rows():
    """Test-month rows (June-December 2017) with B2's prediction, clock extras and the replayed Glicko-2 RD."""
    pred = pd.read_parquet(os.path.join(ROOT, "data", "predictions.parquet"))
    extra = pd.read_parquet(os.path.join(ROOT, "data", "rows_extra.parquet"))
    rd = pd.read_parquet(os.path.join(ROOT, "data", "rows_glicko.parquet"), columns=["player", "game_id", "rd"])
    pred = pred.merge(extra, on=["player", "game_id"], how="left").merge(rd, on=["player", "game_id"], how="left")
    pred["resid"] = pred["score"] - pred["p_B2"]
    pred["established"] = pred["rd"] < 110
    pred["idle_bin"] = pd.cut(pred["idle_s"], IDLE_BINS, labels=IDLE_LABELS, right=False)
    return pred


def contrast(df, col, value="resid", weights=None, seed=0):
    """Mean of `value` after a streak of 2+ (in `col`) minus after 0 of that kind. Returns dict."""
    a = df[col].values >= 2
    b = df[col].values == 0
    if a.sum() < 30 or b.sum() < 30:
        return {"diff": np.nan, "lo": np.nan, "hi": np.nan, "se": np.nan, "n_streak": int(a.sum()), "n_base": int(b.sum())}
    w = None if weights is None else df[weights].values
    d, lo, hi, se = player_bootstrap_diff(df["player"].values, df[value].values, a, b, seed=seed, weights=w)
    return {"diff": d, "lo": lo, "hi": hi, "se": se, "n_streak": int(a.sum()), "n_base": int(b.sum())}


def by_bins(df, col, group=None, bin_col="idle_bin", labels=IDLE_LABELS, **kw):
    """The contrast in every time bin (and optionally every level of `group`)."""
    out = []
    groups = [(None, df)] if group is None else list(df.groupby(group, observed=True))
    for gname, gdf in groups:
        for b in labels:
            r = contrast(gdf[gdf[bin_col] == b], col, **kw)
            out.append({**({} if group is None else {group: gname}), "time": b, **r})
    return pd.DataFrame(out)


def fmt_cell(r):
    if np.isnan(r["diff"]):
        return "–"
    return f"{r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"


def wide(tab, group=None):
    """Bins as columns, one row per group (or one row), each cell 'diff [lo, hi]'."""
    tab = tab.copy()
    tab["cell"] = tab.apply(fmt_cell, axis=1)
    idx = group if group else (lambda _: "all")
    if group is None:
        tab["_g"] = "all"
        idx = "_g"
    w = tab.pivot(index=idx, columns="time", values="cell")
    return w[[c for c in IDLE_LABELS if c in w.columns]]
