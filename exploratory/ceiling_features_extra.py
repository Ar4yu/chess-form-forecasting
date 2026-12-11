"""CEIL: order-free summaries of each player's past, for a clean "shuffle" control. EXPLORATORY (2017 dev).

The naive leakage check (permute each player's surprises in time, then rebuild the features) puts surprises from the
player's FUTURE games (including test months, sometimes the game being forecast) into the history features, so it
leaks the player's future average. This file builds the past-only, order-free version instead ("mean-field shuffle"):
for row i with finished earlier games k (end_k <= t_i, same player-pool):

  mean_r     mean of their surprises (NaN if none): the player's average surprise to date
  n_fin      how many there are
  W_fast, W_slow   sum over them of exp(-(t_i - t_k)/tau), tau = 30 min, 2 days (the states' weights with every r = 1)
  fast_mf, slow_mf = W * mean_r: the EXPECTED fast and slow state if the past surprises were randomly re-ordered
  s28d       the finished-games state with tau = 28 days (a long-memory state, for the "full_plus" variant)

Same rows and row order as data/overnight/ceil/features.parquet. Writes .../features_extra.parquet.
Usage: python -m scripts.ceiling_features_extra
"""
import json
import os
import time

import numpy as np
import pandas as pd

from exploratory.ceiling_features import OUT, WT, load_rows
from src.form import end_times, form_features_finished


def main():
    t0 = time.time()
    frozen = json.load(open(os.path.join(WT, "results", "prereg_frozen.json")))
    tf, tsl = frozen["tau_fast_s"], frozen["tau_slow_s"]
    f = pd.read_parquet(os.path.join(OUT, "features.parquet"), columns=["player", "game_id", "ts", "grp", "r_self"])
    rows = load_rows()
    assert (rows["game_id"].values == f["game_id"].values).all() and (rows["player"].values == f["player"].values).all()
    ts, grp, r = f["ts"].values, f["grp"].values, f["r_self"].values.astype(float)
    pos = rows.groupby(grp).cumcount().values
    end = end_times(ts, rows["duration_s"].values, rows["base_s"].values, rows["inc_s"].values, rows["n_ply"].values,
                    rule="finished", buffer_s=0.0)
    huge = 1e15
    taus = [tf, tsl, 28 * 86400.0, huge]
    S = form_features_finished(grp, pos, ts, end, r, taus).astype(np.float64)
    W = form_features_finished(grp, pos, ts, end, np.ones(len(r)), taus).astype(np.float64)
    n_fin = np.rint(W[:, 3]).astype(np.int32)
    mean_r = np.where(n_fin > 0, S[:, 3] / np.maximum(W[:, 3], 1e-9), np.nan)
    out = pd.DataFrame({"mean_r": mean_r.astype(np.float32), "n_fin": n_fin,
                        "W_fast": W[:, 0].astype(np.float32), "W_slow": W[:, 1].astype(np.float32),
                        "fast_mf": np.nan_to_num(W[:, 0] * mean_r).astype(np.float32),
                        "slow_mf": np.nan_to_num(W[:, 1] * mean_r).astype(np.float32),
                        "s28d": S[:, 2].astype(np.float32)})
    # sanity: n_fin never exceeds the number of earlier games
    assert (n_fin <= pos).all()
    out.to_parquet(os.path.join(OUT, "features_extra.parquet"), index=False)
    print(f"wrote features_extra.parquet {time.time() - t0:.0f} s; rows with n_fin < n_prev: {(n_fin < pos).mean():.2%}")


if __name__ == "__main__":
    main()
