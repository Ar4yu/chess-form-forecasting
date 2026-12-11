"""REP part B fit: is a player's past engine accuracy a "true strength" signal the rating misses? (EXPLORATORY, 2017 dev)

1. Every evaluated game (scripts.rep_engine, our Stockfish, one evaluation source) gives an accuracy for both sides.
   Observation = (username, game end time, accuracy, own rating, opponent rating, pool, colour).
2. Expected accuracy given ratings: OLS per pool on AUGUST observations only (acc ~ 1 + elo/400 + (elo-opp)/400 +
   white). Residual a = accuracy minus expected. a / (slope on own rating) = the accuracy-implied rating minus the
   actual rating ("is the rating lagging?"), in rating points.
3. State of a player at the start of a game = their observations from games that had FINISHED before it started
   (end = start + clock used): shrunk mean sum(a)/(n + k) with k from method of moments on August, and a decayed mean
   (tau 14 days). Opponent's state likewise (available only when the opponent has evaluated games, i.e. mostly when
   the opponent is also a sampled player).
4. Rows: cohort rows September-December with the paper's F2 / F2+opponent-form predictions; rolling origins, fit on
   September..m-1, test October, November, December (scripts.rep_fitlib).

Usage: python -m scripts.rep_engine_fit
"""
import glob
import os
import time

import numpy as np
import pandas as pd

from exploratory.rep_fitlib import gains_table, load_base, rolling_fit, POOLS
from exploratory.opp_common import twoway_draws, fmt

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(WT, "data", "rep")
ED = os.path.join(REP, "engine")
MAIN = os.environ.get("ML4TS_DATA_ROOT", os.path.join(WT, "data"))
MONTHS = ["2017-08", "2017-09", "2017-10", "2017-11", "2017-12"]
TESTS = ["2017-10", "2017-11", "2017-12"]
FIT_FROM = "2017-09"
TAU = 14 * 86400.0
T0 = np.datetime64("2017-04-01T00:00:00", "s").astype(np.int64)


def observations():
    E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(ED, "out", "part-*.parquet")))])
    E = E[E["acc_w"].notna() & E["acc_b"].notna()].drop_duplicates("game_id")
    R = pd.read_parquet(os.path.join(MAIN, "rows_cohort.parquet"),
                        columns=["player", "opponent", "game_id", "ts", "month", "pool", "is_white", "elo", "opp_elo"])
    R = R[R["month"].isin(MONTHS) & R["pool"].isin(POOLS)]
    X = pd.read_parquet(os.path.join(MAIN, "rows_extra.parquet"), columns=["player", "game_id", "duration_s"])
    R = R.merge(X, on=["player", "game_id"], how="left")
    R = R.merge(E[["game_id", "acc_w", "acc_b", "acpl_w", "acpl_b", "n_eval"]], on="game_id", how="inner")
    t = (R["ts"].values.astype("datetime64[s]").astype(np.int64) - T0).astype(float)
    end = t + np.nan_to_num(R["duration_s"].values.astype(float))
    w = R["is_white"].values.astype(bool)
    own = pd.DataFrame({"name": R["player"].values, "game_id": R["game_id"].values, "end": end, "month": R["month"].values,
                        "pool": R["pool"].values, "acc": np.where(w, R["acc_w"], R["acc_b"]),
                        "acpl": np.where(w, R["acpl_w"], R["acpl_b"]), "elo": R["elo"].values,
                        "opp_elo": R["opp_elo"].values, "white": w.astype(float), "n_eval": R["n_eval"].values})
    opp = pd.DataFrame({"name": R["opponent"].values, "game_id": R["game_id"].values, "end": end, "month": R["month"].values,
                        "pool": R["pool"].values, "acc": np.where(w, R["acc_b"], R["acc_w"]),
                        "acpl": np.where(w, R["acpl_b"], R["acpl_w"]), "elo": R["opp_elo"].values,
                        "opp_elo": R["elo"].values, "white": (~w).astype(float), "n_eval": R["n_eval"].values})
    O = pd.concat([own, opp], ignore_index=True).drop_duplicates(["name", "game_id"])
    return O, len(E)


def expected_model(O):
    coefs = {}
    O["exp_acc"] = np.nan
    for pl in POOLS:
        f = (O["month"] == "2017-08") & (O["pool"] == pl)
        Xf = np.column_stack([np.ones(f.sum()), O.loc[f, "elo"] / 400, (O.loc[f, "elo"] - O.loc[f, "opp_elo"]) / 400,
                              O.loc[f, "white"]])
        b, *_ = np.linalg.lstsq(Xf, O.loc[f, "acc"].values, rcond=None)
        coefs[pl] = b
        s = O["pool"] == pl
        Xs = np.column_stack([np.ones(s.sum()), O.loc[s, "elo"] / 400, (O.loc[s, "elo"] - O.loc[s, "opp_elo"]) / 400,
                              O.loc[s, "white"]])
        O.loc[s, "exp_acc"] = Xs @ b
    O["a"] = O["acc"] - O["exp_acc"]
    return coefs


def states(O, names, ts, k):
    """For query (name, start ts): n, sum a, decayed sums over the name's observations with end < ts."""
    O = O.sort_values(["name", "end"])
    un, oi = np.unique(O["name"].values, return_inverse=True)
    key_o = oi.astype(np.int64) * 10**9 + O["end"].values.astype(np.int64)
    Pa = np.concatenate([[0.0], np.cumsum(O["a"].values)])
    ew = np.exp(O["end"].values / TAU - 30.0)
    Pw = np.concatenate([[0.0], np.cumsum(ew)])
    Pwa = np.concatenate([[0.0], np.cumsum(ew * O["a"].values)])
    qi = np.searchsorted(un, names)
    ok = (qi < len(un)) & (un[np.minimum(qi, len(un) - 1)] == names)
    qi = np.where(ok, qi, 0).astype(np.int64)
    lo = np.searchsorted(key_o, qi * 10**9)
    hi = np.searchsorted(key_o, qi * 10**9 + ts.astype(np.int64))
    lo, hi = np.where(ok, lo, 0), np.where(ok, hi, 0)
    n = hi - lo
    sa = Pa[hi] - Pa[lo]
    scale = np.exp(-(ts / TAU - 30.0))
    wd = (Pw[hi] - Pw[lo]) * scale
    wa = (Pwa[hi] - Pwa[lo]) * scale
    return n, sa / (n + k), wa / (wd + k / 4.0)


def main():
    t0 = time.time()
    O, n_games = observations()
    coefs = expected_model(O)
    slope = {pl: coefs[pl][1] / 400 for pl in POOLS}  # accuracy points per rating point
    # method-of-moments shrinkage on August: players with >= 10 observations
    aug = O[O["month"] == "2017-08"]
    gstat = aug.groupby("name")["a"].agg(["mean", "count", "var"])
    gs = gstat[gstat["count"] >= 10]
    sig2 = aug["a"].var()
    tau2 = max(gs["mean"].var() - (sig2 / gs["count"]).mean(), 1e-6)
    k = sig2 / tau2
    print(f"{n_games:,} evaluated games, {len(O):,} player-observations; per-game residual SD {np.sqrt(sig2):.2f} "
          f"accuracy points; between-player SD {np.sqrt(tau2):.2f}; shrinkage k = {k:.1f} games", flush=True)
    d = load_base(["2017-09"] + TESTS)
    rc = pd.read_parquet(os.path.join(MAIN, "rows_cohort.parquet"), columns=["player", "game_id", "ts", "n_prev_pool"])
    d = d.merge(rc, on=["player", "game_id"], how="left", validate="one_to_one")
    gl = pd.read_parquet(os.path.join(MAIN, "rows_glicko_safe.parquet"), columns=["player", "game_id", "rd"])
    d = d.merge(gl, on=["player", "game_id"], how="left", validate="one_to_one")
    ts = (d["ts"].values.astype("datetime64[s]").astype(np.int64) - T0).astype(float)
    n_o, s_o, dec_o = states(O, d["player"].values, ts, k)
    n_p, s_p, dec_p = states(O, d["opponent"].values, ts, k)
    d["own_n"], d["own_acc"], d["own_dec"] = n_o, s_o, dec_o
    d["opp_n"], d["opp_acc"], d["opp_dec"] = n_p, s_p, dec_p
    d["own_has"], d["opp_has"] = (n_o > 0).astype(float), (n_p > 0).astype(float)
    d["own_logn"], d["opp_logn"] = np.log1p(n_o), np.log1p(n_p)
    sl = d["pool"].map(slope).values
    d["own_gap_pts"] = d["own_acc"] / sl  # accuracy-implied rating minus rating, rating points
    te = d["month"].isin(TESTS).values
    cov = (f"Test rows October–December: {te.sum():,}. Player has at least one earlier evaluated game: "
           f"{d.loc[te, 'own_has'].mean():.1%} (median {d.loc[te, 'own_n'].median():.0f} earlier evaluated games); "
           f"opponent has one: {d.loc[te, 'opp_has'].mean():.1%}.")
    print(cov, flush=True)
    blocks = [("B0 coverage controls (has / log count of evaluated games)", ["own_has", "own_logn", "opp_has", "opp_logn"]),
              ("B1 player's past accuracy state (shrunk + 14-day decayed)", ["own_acc", "own_dec"]),
              ("B2 opponent's past accuracy state", ["opp_acc", "opp_dec"])]
    preds, cf = rolling_fit(d, blocks, TESTS, FIT_FROM)
    md = ["# Engine accuracy as a 'true strength' signal: full tables (EXPLORATORY, 2017 dev)", "",
          f"{n_games:,} games evaluated by our Stockfish (see REP_PROGRESS for nodes and timing); {len(O):,} "
          f"player-game accuracy observations. Expected accuracy fitted on August: accuracy points per 100 rating "
          + ", ".join(f"{pl} {slope[pl] * 100:.2f}" for pl in POOLS) + ".",
          f"Per-game accuracy residual SD {np.sqrt(sig2):.2f} points; SD of players' true mean residual "
          f"{np.sqrt(tau2):.2f} points; shrinkage k = {k:.1f} games.", "", cov, ""]
    for bc, P in preds.items():
        tab, per, V, dr = gains_table(d, P, blocks, TESTS)
        md += [f"## Baseline {bc.replace('p_', '')}", "", tab.to_markdown(index=False), "", per.to_markdown(index=False), ""]
        print(bc, "\n", tab.to_string(), flush=True)
        if bc == "p_F2all":
            from src.form import logloss
            y = d["y"].values[te]
            gain = logloss(y, P[2][te]) - logloss(y, P[1][te])  # B1 vs B0
            sub = []
            n_prev = d["n_prev_pool"].values[te]
            rd = d["rd"].values[te]
            for lab, s in [("player has < 30 earlier games in the pool", n_prev < 30),
                           ("30–199", (n_prev >= 30) & (n_prev < 200)), (">= 200", n_prev >= 200),
                           ("Glicko RD >= 80 (unsettled)", rd >= 80), ("RD 60–80", (rd >= 60) & (rd < 80)),
                           ("RD < 60 (settled)", rd < 60),
                           ("player has >= 5 evaluated earlier games", d["own_n"].values[te] >= 5)]:
                if s.sum() < 1000:
                    continue
                ds = twoway_draws(d["player"].values[te][s], d["opponent"].values[te][s], gain[s][:, None], n_boot=300)
                sub.append({"rows": lab, "n": f"{s.sum():,}", "B1 − B0 ×10⁻⁴ [two-way 95%, 300 draws]": fmt(gain[s].mean(), ds[:, 0])})
            md += ["### Where the accuracy gain sits (B1 vs B0, baseline F2)", "", pd.DataFrame(sub).to_markdown(index=False), ""]
    c = cf[(cf["base"] == "p_F2all") & (cf["model"].str.startswith("B2"))].groupby("pool").mean(numeric_only=True)
    sd_acc = d.loc[te, "own_acc"].std()
    md += ["## Weights (baseline F2, full model, mean over origins)", "", c.round(4).to_markdown(), "",
           f"SD of the player's shrunk accuracy state on test rows: {sd_acc:.2f} accuracy points "
           f"(≈ {d.loc[te, 'own_gap_pts'].std():.0f} rating points of 'implied minus actual').", ""]
    open(os.path.join(WT, "results", "rep_engine_tables.md"), "w").write("\n".join(md) + "\n")
    d.loc[te, ["player", "opponent", "game_id", "month", "pool", "y", "own_n", "own_acc", "own_gap_pts", "opp_n",
               "n_prev_pool", "rd"]].to_parquet(os.path.join(REP, "engine_rows.parquet"), index=False)
    print(f"done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
