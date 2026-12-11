"""Batch 5, one 30-minute attempt: why does accuracy-implied minus actual rating change sit at -25 to -48 points even
at zero streak (draft/accuracy_to_rating.md)? Three suspects, each checked on the same rows:
  1. a time trend: ratings drift up over a player's history (elo_rel > 0 on average) while accuracy barely moves;
  2. the slope: the implied rating divides by the CROSS-SECTIONAL slope of accuracy on rating (between players), but a
     player's own accuracy may move far less per rating point than that (within-player slope);
  3. the baseline window: games 7+ back vs 1+ or 20+ back.
Usage: .venv/bin/python -m scripts.accuracy_offset
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.data import ROOT
from src.provenance import stamp


def baseline(n_prev, x, back, roll=20, rmin=3):
    csum = np.concatenate([[0.0], np.cumsum(x)])
    k = np.searchsorted(n_prev, n_prev - (back - 1), side="right")
    start = np.maximum(0, k - roll)
    cnt = k - start
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (csum[k] - csum[start]) / cnt
    return np.where(cnt >= rmin, b, np.nan)


def main():
    r = pd.read_parquet(os.path.join(ROOT, "data", "accuracy_rows.parquet"))
    r = r[(r["source"] == "dump") & (r["month"] >= "2017-05")].copy()
    train = pd.read_parquet(os.path.join(ROOT, "data", "accuracy_rows.parquet"))
    train = train[(train["source"] == "dump") & (train["month"] == "2017-04")]
    r["implied"] = np.nan
    slopes = {}
    for pool, part in r.groupby("pool"):
        tr = train[train["pool"] == pool]
        inv = LinearRegression().fit(tr[["elo"]].values, tr["accuracy"].values)
        slopes[pool] = inv.coef_[0]
        r.loc[part.index, "implied"] = (part["accuracy"] - inv.intercept_) / inv.coef_[0]
    r = r.sort_values(["player", "pool", "ts"]).reset_index(drop=True)
    L = ["# The accuracy → rating offset: one attempt (batch 5, EXPLORATORY)", "",
         "Inverse calibration fitted on April 2017 (dump evaluations), applied May–December. Rows: dump-evaluated games "
         "of cohort players (a selected subset; `draft/eval_selection.md`).", ""]
    res = []
    for back in (1, 7, 20):
        ir = np.full(len(r), np.nan)
        er = np.full(len(r), np.nan)
        for _, idx in r.groupby(["player", "pool"]).indices.items():
            n = r["n_prev_pool"].values[idx]
            ir[idx] = r["implied"].values[idx] - baseline(n, r["implied"].values[idx], back)
            er[idx] = r["elo"].values[idx] - baseline(n, r["elo"].values[idx], back)
        ok = ~np.isnan(ir)
        res.append({"baseline = measured games at least k back": str(back), "mean implied change": ir[ok].mean(),
                    "mean actual change": er[ok].mean(), "implied minus actual": (ir - er)[ok].mean(), "rows": f"{ok.sum():,}"})
    L += ["## 1 and 3. The offset over all rows, by baseline window", "", pd.DataFrame(res).to_markdown(index=False, floatfmt="+.1f"), ""]

    # 2. within-player slope of accuracy on rating vs the cross-sectional slope
    rows = []
    for pool, d in r.groupby("pool"):
        g = d.groupby("player")
        dm_acc = d["accuracy"] - g["accuracy"].transform("mean")
        dm_elo = d["elo"] - g["elo"].transform("mean")
        within = (dm_acc * dm_elo).sum() / (dm_elo ** 2).sum()
        rows.append({"pool": pool, "between-player slope (accuracy per 100 rating points, April fit)": 100 * slopes[pool],
                     "within-player slope (same, player fixed effects)": 100 * within,
                     "ratio within / between": within / slopes[pool],
                     "sd of a player's rating over the window (median)": g["elo"].std().median()})
    L += ["## 2. Within-player vs between-player slope", "", pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3f"), ""]
    out = "\n".join(L + [stamp(0)])
    with open(os.path.join(ROOT, "draft", "accuracy_offset.md"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
