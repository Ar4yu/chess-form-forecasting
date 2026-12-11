"""CEIL: transparent logistic versions of what LightGBM found. EXPLORATORY (2017 dev), June-December 2017.

Same rolling origins and fitter as F2 (per pool, Newton/IRLS, fitted on train+valid, test month scored once):
  L1 = B2 + log RD + log(1 + games so far) + rating/1000                      (no surprises; linear "nohist")
  L2 = L1 + fast + slow                                                      (F2 on top of L1)
  L3 = L2 + fast x log RD + slow x log RD + fast x log(1+games) + slow x log(1+games)
       (lets the weight on the states depend on how settled the rating is)
  F2x = F2 + the four interactions above, without the L1 main effects        (F2 with rating-uncertainty-dependent weights)
Inputs standardised on the fit months before fitting. Writes data/overnight/ceil/preds_lin.parquet.

Usage: python -m scripts.ceiling_linear
"""
import os

import numpy as np
import pandas as pd

from exploratory.ceiling_features import OUT, POOLS
from exploratory.ceiling_lgbm import ORIGINS
from src.data import STUDY_MONTHS
from src.form import fit_logit, predict_logit


def main():
    df = pd.read_parquet(os.path.join(OUT, "features.parquet"),
                         columns=["player", "game_id", "month", "pool_name", "y", "d", "white", "elo", "rd", "n_prev",
                                  "fast", "slow"])
    y = df["y"].values.astype(float)
    month, pool = df["month"].values, df["pool_name"].values
    d, w = df["d"].values.astype(float), df["white"].values.astype(float)
    lrd = np.log(df["rd"].values.astype(float))
    lng = np.log1p(df["n_prev"].values.astype(float))
    el = df["elo"].values.astype(float) / 1000
    fa, sl = df["fast"].values.astype(float), df["slow"].values.astype(float)
    inter = [fa * lrd, sl * lrd, fa * lng, sl * lng]
    designs = {"lin1": [d, w, lrd, lng, el],
               "lin2": [d, w, lrd, lng, el, fa, sl],
               "lin3": [d, w, lrd, lng, el, fa, sl] + inter,
               "f2x": [d, w, fa, sl] + inter}
    preds = {k: np.full(len(df), np.nan) for k in designs}
    coefs = []
    for t_i, test_m in enumerate(ORIGINS):
        fit = np.isin(month, STUDY_MONTHS[:t_i + 2])
        test = month == test_m
        for k, cols in designs.items():
            X = np.column_stack(cols)
            for pl in POOLS:
                f, q = fit & (pool == pl), test & (pool == pl)
                mu, sd = X[f].mean(0), X[f].std(0)
                mu[:2], sd[:2] = 0, 1  # keep d and white on their own scale, as in B2
                b = fit_logit((X[f] - mu) / sd, y[f])
                preds[k][q] = predict_logit(b, (X[q] - mu) / sd)
                if k == "f2x":
                    coefs.append({"test": test_m, "pool": pl, **{n: v for n, v in zip(
                        ["a", "d", "white", "fast", "slow", "fast*logRD", "slow*logRD", "fast*logN", "slow*logN"], b)}})
        print(test_m, flush=True)
    te = np.isin(month, ORIGINS)
    out = df.loc[te, ["player", "game_id"]].reset_index(drop=True)
    for k in designs:
        out[f"p_{k}"] = preds[k][te]
    out.to_parquet(os.path.join(OUT, "preds_lin.parquet"), index=False)
    pd.DataFrame(coefs).groupby("pool").mean(numeric_only=True).to_csv(os.path.join(OUT, "coefs_f2x.csv"))
    print(pd.DataFrame(coefs).groupby("pool").mean(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main()
