"""REP part E (optional): per-player volatility (EXPLORATORY, 2017 dev).

Volatility state = how much a player's recent results swing around what the April-fit B2 expected:
  vol = sqrt( (sum_j w_j r_j^2 + k * s2) / (sum_j w_j + k) ),  w_j = exp(-(t - t_j)/tau), tau = 7 days,
over the player's games in the same pool that had FINISHED before this game started (project's end rule), shrunk to
the pool's residual variance s2 with k = 10 games. Cohort rows only (opponents' histories are not needed).
Two questions:
  E1. Does volatility change the expected score?  Terms vol and vol x (rating difference/400) on top of F2.
      (A volatile player should be pulled toward 0.5: the favourite's edge shrinks; a negative vol x diff weight.)
  E2. Draws: a logistic model for P(draw) per pool with |diff|/400 and mean rating/400; does adding the player's
      volatility improve the draw log loss?
Rolling origins: fit on June..m-1, test July-December. Two-way intervals.

Usage: python -m scripts.rep_volatility
"""
import os
import time

import numpy as np
import pandas as pd

from exploratory.opp_common import fit_logit_offset, fmt, load_cohort, predict_offset, twoway_draws, frozen
from exploratory.rep_fitlib import POOLS, gains_table, load_base, rolling_fit
from src.form import end_times, form_features_finished, logloss

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = ["2017-07", "2017-08", "2017-09", "2017-10", "2017-11", "2017-12"]
FIT_FROM = "2017-06"
TAU = 7 * 86400.0
K = 10.0


def main():
    t0 = time.time()
    rows = load_cohort()  # sorted by player, pool, ts, game_id; has r, ts_s, end_s
    grp = pd.factorize(rows["player"].astype(str) + "|" + rows["pool"].astype(str))[0]
    pos = pd.Series(grp).groupby(grp).cumcount().values
    ts, end = rows["ts_s"].values, rows["end_s"].values
    r = rows["r"].values
    S2 = form_features_finished(grp, pos, ts, end, (r ** 2).astype(np.float64), [TAU])[:, 0]
    W = form_features_finished(grp, pos, ts, end, np.ones(len(r)), [TAU])[:, 0]
    s2 = rows.groupby("pool")["r"].transform(lambda x: (x ** 2).mean()).values
    rows["vol"] = np.sqrt(np.maximum(S2 + K * s2, 0) / (np.maximum(W, 0) + K))
    rows["vol_n"] = W
    # Pearson version (primary): z = r / sqrt(p(1-p)) with p the April-B2 expected score, so a player who meets
    # evenly matched opponents is not 'volatile' just because even games are less predictable; and the spread is
    # taken around the player's own recent mean (so a hot or cold run is not counted as volatility).
    p = np.clip(rows["score"].values - r, 0.02, 0.98)
    z = r / np.sqrt(p * (1 - p))
    Z1 = form_features_finished(grp, pos, ts, end, z.astype(np.float64), [TAU])[:, 0]
    Z2 = form_features_finished(grp, pos, ts, end, (z ** 2).astype(np.float64), [TAU])[:, 0]
    zz = rows.assign(z2=z ** 2).groupby("pool")["z2"].transform("mean").values
    Wp = np.maximum(W, 0)
    m1 = Z1 / (Wp + K)
    rows["volP"] = np.sqrt(np.maximum((Z2 + K * zz) / (Wp + K) - m1 ** 2, 1e-6))
    print(f"volatility built ({time.time() - t0:.0f} s); mean {rows['vol'].mean():.3f}, SD {rows['vol'].std():.3f}", flush=True)
    d = load_base(["2017-06"] + TESTS)
    d = d.merge(rows[["player", "game_id", "vol", "volP", "vol_n", "diff", "elo", "opp_elo"]], on=["player", "game_id"],
                how="left", validate="one_to_one")
    d["vol_c"] = d["vol"] - d.groupby("pool")["vol"].transform("mean")
    d["vol_x_diff"] = d["vol_c"] * d["diff"] / 400.0
    d["volP_c"] = d["volP"] - d.groupby("pool")["volP"].transform("mean")
    d["volP_x_diff"] = d["volP_c"] * d["diff"] / 400.0
    d["diff3"] = (d["diff"] / 400.0) ** 3
    # activity control: a player with few recent games has a shrunk (prior-like) volatility AND a less settled
    # rating (the paper's Glicko-RD story), so log recent-game weight and its product with diff go in first
    d["logW"] = np.log1p(np.maximum(d["vol_n"].values, 0))
    d["logW_x_diff"] = (d["logW"] - d["logW"].mean()) * d["diff"] / 400.0
    data_root = os.environ.get("ML4TS_DATA_ROOT", os.path.join(WT, "data"))
    gl = pd.read_parquet(os.path.join(data_root, "rows_glicko_safe.parquet"),
                         columns=["player", "game_id", "rd", "opp_rd"])
    d = d.merge(gl, on=["player", "game_id"], how="left", validate="one_to_one")
    for c_ in ("rd", "opp_rd"):
        d[c_ + "_c"] = (d[c_] - d[c_].mean()) / 100.0
        d[c_ + "_x_diff"] = d[c_ + "_c"] * d["diff"] / 400.0
    blocks = [("E0 controls: cubic rating difference, recent activity, activity × difference", ["diff3", "logW", "logW_x_diff"]),
              ("E0b control: player's own Glicko RD (safe replay) and RD × difference", ["rd_c", "rd_x_diff"]),
              ("E1 volatility (Pearson, around own mean) and × rating difference", ["volP_c", "volP_x_diff"]),
              ("E1b raw RMS residual and × rating difference", ["vol_c", "vol_x_diff"]),
              # DIAGNOSTIC ONLY, not a feature: for ~95% of rows rows_glicko_safe's opp_rd is 'implied' by inverting
              # the Glicko update with the opponent's rating change IN THIS GAME and this game's score
              # (scripts/glicko_replay.py, opp_rd_source == 'implied'), i.e. it is post-game information.
              ("Z DIAGNOSTIC ONLY (post-game information, not a feature): opponent RD implied from this game's rating change", ["opp_rd_c", "opp_rd_x_diff"])]
    md = ["# Volatility (optional part E): full tables (EXPLORATORY, 2017 dev)", "",
          f"Volatility = shrunk 7-day decayed RMS of the player's own score residuals in the pool (k = {K:.0f}). "
          f"Raw version mean {d['vol'].mean():.3f}, SD {d['vol'].std():.3f} (score units). Primary (Pearson) version: "
          f"mean {d['volP'].mean():.3f}, SD {d['volP'].std():.3f} (units of a binomial SD; 1 = as noisy as a coin with p).", ""]
    preds, cf = rolling_fit(d, blocks, TESTS, FIT_FROM)
    for bc, P in preds.items():
        tab, per, V, dr = gains_table(d, P, blocks, TESTS)
        md += [f"## E1, baseline {bc.replace('p_', '')}", "", tab.to_markdown(index=False), "", per.to_markdown(index=False), ""]
        print(bc, "\n", tab.to_string(), flush=True)
    # where does the E1 step gain sit? (Glicko RD from data/rows_glicko_safe.parquet, earlier games in the pool)
    gl = pd.read_parquet(os.path.join(data_root, "rows_glicko_safe.parquet"),
                         columns=["player", "game_id", "rd", "n_prev_pool"])
    dd_ = d[["player", "game_id"]].merge(gl, on=["player", "game_id"], how="left")
    te_ = d["month"].isin(TESTS).values
    P = preds["p_F2all"]
    g1 = logloss(d["y"].values[te_], P[3][te_]) - logloss(d["y"].values[te_], P[2][te_])
    rd_, npv = dd_["rd"].values[te_], dd_["n_prev_pool"].values[te_]
    absd = np.abs(d["diff"].values[te_])
    sub = []
    for lab, sm in [("Glicko RD >= 80 (unsettled)", rd_ >= 80), ("RD 60-80", (rd_ >= 60) & (rd_ < 80)),
                    ("RD < 60 (settled)", rd_ < 60), ("< 30 earlier games in pool", npv < 30),
                    (">= 30 earlier games", npv >= 30), ("|rating difference| < 100", absd < 100),
                    ("|rating difference| 100-300", (absd >= 100) & (absd < 300)), ("|rating difference| >= 300", absd >= 300)]:
        ds = twoway_draws(d["player"].values[te_][sm], d["opponent"].values[te_][sm], g1[sm][:, None], n_boot=300)
        sub.append({"rows": lab, "n": f"{sm.sum():,}", "E1 step ×10⁻⁴ [two-way 95%, 300 draws]": fmt(g1[sm].mean(), ds[:, 0])})
    md += ["### Where the E1 gain sits (baseline F2)", "", pd.DataFrame(sub).to_markdown(index=False), ""]
    sdv = d.loc[te_, "volP"].std()
    w = cf[(cf["base"] == "p_F2all") & cf["model"].str.startswith("E1 ")]["volP_x_diff"].mean()
    md += [f"In plain units: one SD of volatility ({sdv:.3f}) changes the weight on (rating difference/400) by "
           f"{w * sdv:+.3f} (the F2 weight is about +1.9). For a 200-point favourite that moves the forecast by about "
           f"{abs(w * sdv * 0.5) * 25:.2f} expected-score points toward 0.5 per SD of extra volatility.", ""]
    c = cf[(cf["base"] == "p_F2all") & cf["model"].str.startswith("E1 ")].groupby("pool").mean(numeric_only=True)[["diff3", "logW", "logW_x_diff", "volP_c", "volP_x_diff"]]
    md += ["E1 weights (per unit of volatility; mean over origins):", "", c.round(4).to_markdown(), ""]
    # E2 draws
    yd = (d["y"].values == 0.5).astype(float)
    month, pool = d["month"].values, d["pool"].values
    Xb = np.column_stack([np.abs(d["diff"].values) / 400.0, (d["elo"].values + d["opp_elo"].values) / 800.0])
    Xv = np.column_stack([Xb, d["volP_c"].values])
    p0, p1 = np.full(len(d), np.nan), np.full(len(d), np.nan)
    for m in TESTS:
        for pl in POOLS:
            f = (month >= FIT_FROM) & (month < m) & (pool == pl)
            q = (month == m) & (pool == pl)
            b0 = fit_logit_offset(Xb[f], yd[f], np.zeros(f.sum()))
            b1 = fit_logit_offset(Xv[f], yd[f], np.zeros(f.sum()))
            p0[q] = predict_offset(b0, Xb[q], 0.0)
            p1[q] = predict_offset(b1, Xv[q], 0.0)
    te = np.isin(month, TESTS)
    Vd = (logloss(yd[te], p1[te]) - logloss(yd[te], p0[te]))[:, None]
    dd = twoway_draws(d["player"].values[te], d["opponent"].values[te], Vd, n_boot=1000)
    md += ["## E2 draws", "",
           f"Draw rate on test rows {yd[te].mean():.2%}. Draw log loss, base (|diff|, rating level, per pool) "
           f"{logloss(yd[te], p0[te]).mean():.5f}; adding the player's volatility changes it by "
           f"**{fmt(Vd.mean(), dd[:, 0])} ×10⁻⁴** (two-way 95%).", ""]
    for pl in POOLS:
        s = te & (pool == pl)
        md.append(f"- {pl}: draw rate {yd[s].mean():.2%}; change {(logloss(yd[s], p1[s]) - logloss(yd[s], p0[s])).mean() * 1e4:+.2f} ×10⁻⁴.")
    # calibration of upsets by volatility tercile (F2 vs F2+E1)
    q = pd.qcut(d.loc[te, "volP"], 3, labels=["low", "mid", "high"])
    fav = (d.loc[te, "p_F2all"] > 0.5)
    cal = pd.DataFrame({"vol tercile": q, "fav": fav, "y": d.loc[te, "y"], "p": d.loc[te, "p_F2all"],
                        "pE": preds["p_F2all"][3][te]})
    ct = cal[cal["fav"]].groupby("vol tercile", observed=True).agg(rows=("y", "size"), actual=("y", "mean"),
                                                                    F2=("p", "mean"), F2_E1=("pE", "mean"))
    md += ["", "## Calibration when the player is the favourite (F2 forecast > 0.5), by the player's volatility tercile", "",
           (ct * [1, 100, 100, 100]).round(2).to_markdown(), "",
           "(actual, F2 and F2+E1 are mean score / forecast in expected-score points.)", ""]
    open(os.path.join(WT, "results", "rep_volatility_tables.md"), "w").write("\n".join(md) + "\n")
    d[["player", "game_id", "diff3", "logW", "logW_x_diff", "rd_c", "rd_x_diff", "volP_c", "volP_x_diff"]].to_parquet(
        os.path.join(WT, "data", "rep", "vol_rows.parquet"), index=False)
    print("\n".join(md[-12:]))
    print(f"done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
