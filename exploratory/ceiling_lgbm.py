"""CEIL (overnight 30 Nov 2026): baselines and LightGBM on the game-start features. EXPLORATORY (2017 dev).

Rolling origins exactly as the paper (scripts.twoway_primary): for test month m_t (June..December 2017),
  train = all months before the validation month, valid = the month before m_t, test = m_t.
Baselines (same code path as scripts.twoway_primary, primary end-time rule):
  B1 = the dump's Elo expected score; B2 = per-pool logistic on d/400 + white, fitted on train+valid;
  F2 = B2 + fast state (tau 30 min) + slow state (tau 2 days), frozen taus, fitted on train+valid;
  F2sel = the same with the fast tau re-chosen on the validation month (the paper's Table 1 row).
LightGBM (objective cross_entropy, target y in {0, 1/2, 1}, 5 threads):
  fit on train, early-stop on valid (and pick num_leaves from a small grid on valid), then refit on train+valid with
  the chosen settings and the best number of rounds, and score the test month once.

Usage:
  python -m scripts.ceiling_lgbm baselines
  python -m scripts.ceiling_lgbm lgbm <variant>      variant in full | nohist | states | f2in | shuffled | b2off
Writes data/overnight/ceil/preds_<name>.parquet and .../lgbm_<variant>_log.json.
"""
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from exploratory.ceiling_features import FAST, K, OUT, POOLS, WT
from src.data import STUDY_MONTHS
from src.form import fit_logit, logloss, predict_logit

SEED = 0
THREADS = int(os.environ.get("CEIL_THREADS", "5"))
ORIGINS = STUDY_MONTHS[2:]
HIST = [f"s{k + 1}_r" for k in range(K)] + [f"s{k + 1}_age" for k in range(K)]
BASE = ["d", "white", "pool", "elo", "rd", "n_prev", "since_start", "since_end", "n30m", "n2h", "n1d"]
VARIANTS = {
    "full": BASE + ["fast", "slow"] + HIST,       # everything at game start
    "shuffled": BASE + ["fast", "slow"] + HIST,   # same, surprises permuted within player-pool (leak check)
    "nohist": BASE,                               # no surprises at all: rating, RD, activity only
    "b2nl": ["d", "white", "pool"],               # B2's own inputs, but nonlinear
    "f2in": ["d", "white", "pool", "fast", "slow"],  # F2's own inputs, but nonlinear
    "states": BASE + ["fast", "slow"],            # no lagged surprises: rating, RD, activity + the two states
    "b2off": BASE + ["fast", "slow"] + HIST,      # full, boosted from the B2 logit (init_score)
    # clean shuffle control: the same past, order destroyed (expected states under random re-ordering of the past)
    "orderless": BASE + ["mean_r", "n_fin", "W_fast", "W_slow", "fast_mf", "slow_mf"] + HIST[K:],
    # F2's own information set: gap, colour, pool and the player's own surprise history with its timing; no rating
    # level, no RD, no activity counts (ages of the last 10 games are part of the history)
    "histonly": ["d", "white", "pool", "fast", "slow"] + HIST + ["mean_r", "s28d"],
    # the same information as histonly with the ORDER destroyed (past only): mean surprise so far, the states' expected
    # values under random re-ordering of the past, the weights, and the ages (timing kept)
    "histonly_orderless": ["d", "white", "pool", "mean_r", "n_fin", "W_fast", "W_slow", "fast_mf", "slow_mf"] + HIST[K:],
    # everything, plus the order-free summaries and a 28-day state
    "full_plus": BASE + ["fast", "slow"] + HIST + ["mean_r", "n_fin", "W_fast", "W_slow", "s28d"],
}
EXTRA = ["mean_r", "n_fin", "W_fast", "W_slow", "fast_mf", "slow_mf", "s28d"]
PARAMS = dict(objective="cross_entropy", metric="cross_entropy", learning_rate=0.05, min_data_in_leaf=2000,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, max_bin=255,
              num_threads=THREADS, seed=SEED, deterministic=True, force_row_wise=True, verbose=-1)
LEAVES = [7, 15, 63, 255]
MAX_ROUNDS = 4000
PATIENCE = 100


def load(variant="full"):
    f = "features_shuffled.parquet" if variant == "shuffled" else "features.parquet"
    df = pd.read_parquet(os.path.join(OUT, f))
    if any(c in VARIANTS.get(variant, []) for c in EXTRA):
        ex = pd.read_parquet(os.path.join(OUT, "features_extra.parquet"))
        assert len(ex) == len(df)
        for c in ex.columns:
            df[c] = ex[c].values
    return df


def baselines():
    t0 = time.time()
    frozen = json.load(open(os.path.join(WT, "results", "prereg_frozen.json")))
    df = load()
    y = df["y"].values.astype(float)
    month, pool = df["month"].values, df["pool_name"].values
    X2 = np.column_stack([df["d"].values.astype(float), df["white"].values.astype(float)])
    slow = df["slow"].values.astype(float)
    Ff = {t: df[f"f_{int(t)}"].values.astype(float) for t in FAST}
    tf = frozen["tau_fast_s"]

    def fit_pred(X, fit, pred):
        p = np.full(len(df), np.nan)
        coefs = {}
        for pl in POOLS:
            f, q = fit & (pool == pl), pred & (pool == pl)
            b = fit_logit(X[f], y[f])
            p[q] = predict_logit(b, X[q])
            coefs[pl] = b.tolist()
        return p, coefs

    p_b2, p_f2, p_sel = (np.full(len(df), np.nan) for _ in range(3))
    log = []
    for t_i, test_m in enumerate(ORIGINS):
        train = np.isin(month, STUDY_MONTHS[:t_i + 1])
        valid, test = month == STUDY_MONTHS[t_i + 1], month == test_m
        fit = train | valid
        p_b2[test] = fit_pred(X2, fit, test)[0][test]
        p, c = fit_pred(np.column_stack([X2, Ff[tf], slow]), fit, test)
        p_f2[test] = p[test]
        curve = [logloss(y[valid], fit_pred(np.column_stack([X2, Ff[t], slow]), train, valid)[0][valid]).mean()
                 for t in FAST]
        t_star = FAST[int(np.argmin(curve))]
        p_sel[test] = fit_pred(np.column_stack([X2, Ff[t_star], slow]), fit, test)[0][test]
        log.append({"test": test_m, "tau_fast_rechosen_s": t_star, "f2_frozen_coefs": c})
        print(test_m, f"tau* {t_star:.0f}s  {time.time() - t0:.0f} s", flush=True)
    te = np.isin(month, ORIGINS)
    out = df.loc[te, ["player", "opponent", "game_id", "month", "pool_name", "y", "p_b1"]].reset_index(drop=True)
    out["p_b2"], out["p_f2"], out["p_f2sel"] = p_b2[te], p_f2[te], p_sel[te]
    out.to_parquet(os.path.join(OUT, "preds_baselines.parquet"), index=False)
    json.dump(log, open(os.path.join(OUT, "baselines_log.json"), "w"), indent=1)
    print(f"baselines done {time.time() - t0:.0f} s", flush=True)


def b2_logit(df, fit, pred):
    """B2 logit fitted on `fit` rows (per pool), evaluated on all rows; used as init_score for variant b2off."""
    y = df["y"].values.astype(float)
    X2 = np.column_stack([df["d"].values.astype(float), df["white"].values.astype(float)])
    pool = df["pool_name"].values
    z = np.zeros(len(df))
    for pl in POOLS:
        f, q = fit & (pool == pl), pool == pl
        b = fit_logit(X2[f], y[f])
        z[q] = b[0] + X2[q] @ b[1:]
    return z


def run_lgbm(variant):
    t0 = time.time()
    feats = VARIANTS[variant]
    df = load(variant)
    y = df["y"].values.astype(np.float32)
    month = df["month"].values
    X = df[feats].to_numpy(np.float32)
    cat = [feats.index("pool")] if "pool" in feats else []
    preds = np.full(len(df), np.nan)
    log, imps = [], []
    for t_i, test_m in enumerate(ORIGINS):
        train = np.isin(month, STUDY_MONTHS[:t_i + 1])
        valid, test = month == STUDY_MONTHS[t_i + 1], month == test_m
        fit = train | valid
        init_tr = init_va = init_fit = init_te = None
        if variant == "b2off":
            z_tr = b2_logit(df, train, None)
            z_fit = b2_logit(df, fit, None)
            init_tr, init_va, init_fit, init_te = z_tr[train], z_tr[valid], z_fit[fit], z_fit[test]
        dtr = lgb.Dataset(X[train], y[train], init_score=init_tr, categorical_feature=cat, free_raw_data=False)
        dva = lgb.Dataset(X[valid], y[valid], init_score=init_va, reference=dtr, categorical_feature=cat)
        best = None
        for nl in LEAVES:
            ev = {}
            m = lgb.train({**PARAMS, "num_leaves": nl}, dtr, num_boost_round=MAX_ROUNDS, valid_sets=[dva],
                          valid_names=["valid"],
                          callbacks=[lgb.early_stopping(PATIENCE, verbose=False), lgb.record_evaluation(ev)])
            v = float(min(ev["valid"]["cross_entropy"]))
            print(f"  {variant} {test_m} leaves {nl}: valid {v:.6f} at {m.best_iteration}  ({time.time() - t0:.0f} s)",
                  flush=True)
            if best is None or v < best[0]:
                best = (v, nl, m.best_iteration)
            # stop the grid early if more leaves got worse
            if best[1] != nl:
                break
        _, nl, it = best
        dfit = lgb.Dataset(X[fit], y[fit], init_score=init_fit, categorical_feature=cat)
        m = lgb.train({**PARAMS, "num_leaves": nl}, dfit, num_boost_round=it)
        raw = m.predict(X[test], raw_score=True)
        if init_te is not None:
            raw = raw + init_te
        preds[test] = 1 / (1 + np.exp(-raw))
        gain = m.feature_importance("gain")
        imps.append(pd.Series(gain / gain.sum(), index=feats, name=test_m))
        log.append({"test": test_m, "num_leaves": nl, "rounds": it, "valid_xent": best[0]})
        print(f"{variant} {test_m}: leaves {nl}, rounds {it}, test ll "
              f"{logloss(y[test].astype(float), preds[test]).mean():.6f}  ({time.time() - t0:.0f} s)", flush=True)
    te = np.isin(month, ORIGINS)
    out = df.loc[te, ["player", "game_id"]].reset_index(drop=True)
    out[f"p_{variant}"] = preds[te]
    out.to_parquet(os.path.join(OUT, f"preds_{variant}.parquet"), index=False)
    pd.concat(imps, axis=1).to_csv(os.path.join(OUT, f"importance_{variant}.csv"))
    json.dump(log, open(os.path.join(OUT, f"lgbm_{variant}_log.json"), "w"), indent=1)
    print(f"{variant} done {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "baselines":
        baselines()
    else:
        run_lgbm(sys.argv[2])
