"""REP part D: play-style clusters and a style x style matchup term (EXPLORATORY, 2017 dev).

Per player, from their own FINISHED earlier study-pool games (all opponents, raw streams; whole calendar months
before the month being forecast, so every game used ended before the 1st of that month):
  opening mix  - as White: share of 1.e4 openings (ECO B, C), 1.d4 closed / Indian (D, E), flank (A);
                 as Black: share of each ECO letter A-E; share of offbeat openings (A00, B00)
  clock use    - mean share of the time budget used (used / (base + increment x own moves)), share of games ending
                 with < 10% of the base time left, share of games lost on time
  game length  - mean plies
  endings      - shares of games: draws, losses by resignation (lost, not on time, not mated), losses by mate,
                 wins by mate, wins on time
  pool mix     - share Bullet, share Classical
Clusters: k-means on standardised features of players with >= 30 games before the first snapshot date (history from the
first streamed month); k chosen by stability (adjusted Rand index between k-means fitted on two random halves of the
players, both applied to all players), 4..12. Monthly assignment for August-December uses the August scaler and
centroids (players with < 30 earlier games form their own 'few games' group).
Test: cohort rows (scripts.rep_fitlib); the first snapshot is 1 August, so the terms are fitted on August..m-1 and
tested on September-December (rolling origins).

Usage: python -m scripts.rep_style
"""
import glob
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from exploratory.rep_compact import hash_names
from exploratory.rep_fitlib import gains_table, load_base, rolling_fit

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(WT, "data", "rep")
COMPACT = os.path.join(REP, "compact")
MODE = os.environ.get("REP_C_MODE", "full")
if MODE == "full":   # clusters fitted on history before 1 August (May-July); test September-December
    SNAP = ["2017-08", "2017-09", "2017-10", "2017-11", "2017-12"]
else:                # fallback: clusters fitted on August only; test October-December
    SNAP = ["2017-09", "2017-10", "2017-11", "2017-12"]
TESTS = SNAP[1:]
FIT_FROM = SNAP[0]
MIN_GAMES = 30
FEATS = ["w_e4", "w_d4", "w_flank", "b_A", "b_B", "b_C", "b_D", "b_E", "offbeat", "time_used", "low_clock",
         "lost_on_time", "plies", "draws", "resign_losses", "mated_losses", "mate_wins", "time_wins", "bullet",
         "classical"]


def month_sums(m, need):
    g = pd.read_parquet(os.path.join(COMPACT, f"month={m}.parquet"),
                        columns=["wh", "bh", "eco", "yw", "n_ply", "base", "inc", "w_used", "b_used", "w_last", "b_last",
                                 "flag", "mate", "pool"])
    L = g["eco"].astype(str).str[0].values
    off = g["eco"].isin(["A00", "B00"]).values.astype(float)
    out = []
    for side in ("w", "b"):
        pid = g["wh" if side == "w" else "bh"].values
        s = np.isin(pid, need)
        y = g["yw"].values if side == "w" else 1 - g["yw"].values
        nm = (g["n_ply"].values + (1 if side == "w" else 0)) // 2
        budget = g["base"].values + g["inc"].values * nm
        used = g[f"{side}_used"].values / np.where(budget > 0, budget, np.nan)
        last = g[f"{side}_last"].values
        flag, mate = g["flag"].values, g["mate"].values
        d = pd.DataFrame({
            "pid": pid, "n": 1.0, "nw": float(side == "w"), "nb": float(side == "b"),
            "w_e4": (side == "w") * np.isin(L, ["B", "C"]), "w_d4": (side == "w") * np.isin(L, ["D", "E"]),
            "w_flank": (side == "w") * (L == "A"),
            **{f"b_{x}": (side == "b") * (L == x) for x in "ABCDE"},
            "offbeat": off, "time_used": np.nan_to_num(np.clip(used, 0, 1.5)), "n_tu": np.isfinite(used).astype(float),
            "low_clock": (last < 0.1 * g["base"].values).astype(float), "lost_on_time": (flag & (y == 0)).astype(float),
            "plies": g["n_ply"].values.astype(float), "draws": (y == 0.5).astype(float),
            "resign_losses": ((y == 0) & ~flag & ~mate).astype(float), "mated_losses": ((y == 0) & mate).astype(float),
            "mate_wins": ((y == 1) & mate).astype(float), "time_wins": ((y == 1) & flag).astype(float),
            "bullet": (g["pool"].values == 1).astype(float), "classical": (g["pool"].values == 2).astype(float)})[s]
        out.append(d.groupby("pid").sum())
    r = pd.concat(out).groupby(level=0).sum()
    r["month"] = m
    return r


def snapshot(S, m):
    """Feature vector per player from all months strictly before m."""
    s = S[S["month"] < m].drop(columns="month").groupby(level=0).sum()
    F = pd.DataFrame(index=s.index)
    nw, nb, n = s["nw"].clip(lower=1), s["nb"].clip(lower=1), s["n"]
    for c in ["w_e4", "w_d4", "w_flank"]:
        F[c] = s[c] / nw
    for x in "ABCDE":
        F[f"b_{x}"] = s[f"b_{x}"] / nb
    F["time_used"] = s["time_used"] / s["n_tu"].clip(lower=1)
    for c in ["offbeat", "low_clock", "lost_on_time", "plies", "draws", "resign_losses", "mated_losses", "mate_wins",
              "time_wins", "bullet", "classical"]:
        F[c] = s[c] / n
    F["n_games"] = n
    return F


def main():
    t0 = time.time()
    months = sorted(os.path.basename(p)[6:13] for p in glob.glob(os.path.join(COMPACT, "month=*.parquet")))
    data_root = os.environ.get("ML4TS_DATA_ROOT", os.path.join(WT, "data"))
    rc = pd.read_parquet(os.path.join(data_root, "rows_cohort.parquet"),
                         columns=["player", "opponent", "month"])
    rc = rc[rc["month"].isin(SNAP)]
    names = pd.unique(pd.concat([rc["player"], rc["opponent"]]))
    hmap = pd.Series(hash_names(names), index=names)
    need = np.unique(hmap.values)
    S = pd.concat([month_sums(m, need) for m in months if m <= SNAP[-1]])
    print(f"monthly sums for {len(need):,} players from {months} ({time.time() - t0:.0f} s)", flush=True)
    F0 = snapshot(S, SNAP[0])
    E = F0[F0["n_games"] >= MIN_GAMES]
    mu, sd = E[FEATS].mean(), E[FEATS].std().replace(0, 1)
    Z = ((E[FEATS] - mu) / sd).values
    rng = np.random.default_rng(0)
    stab, inert = [], []
    for k in range(4, 13):
        aris = []
        for rep in range(3):
            perm = rng.permutation(len(Z))
            h1, h2 = perm[: len(Z) // 2], perm[len(Z) // 2:]
            a = KMeans(k, n_init=4, random_state=rep).fit(Z[h1]).predict(Z)
            b = KMeans(k, n_init=4, random_state=100 + rep).fit(Z[h2]).predict(Z)
            aris.append(adjusted_rand_score(a, b))
        km = KMeans(k, n_init=4, random_state=0).fit(Z)
        stab.append({"k": k, "stability ARI (3 split-half pairs)": f"{np.mean(aris):.3f}", "ari": np.mean(aris),
                     "within-cluster SS per player": f"{km.inertia_ / len(Z):.2f}"})
        print(stab[-1], flush=True)
    st = pd.DataFrame(stab)
    # most stable k; ties (within 0.02) go to the larger k
    best = st["ari"].max()
    K = int(st.loc[st["ari"] >= best - 0.02, "k"].max())
    km = KMeans(K, n_init=10, random_state=0).fit(Z)
    cent = pd.DataFrame(km.cluster_centers_ * sd.values + mu.values, columns=FEATS)
    cent["players"] = np.bincount(km.labels_, minlength=K)
    # monthly assignments with the August scaler and centroids
    assign, ngames = {}, {}
    for m in SNAP:
        Fm = snapshot(S, m)
        ngames[m] = Fm["n_games"]
        lab = pd.Series(K, index=Fm.index)  # K = 'few games'
        ok = Fm["n_games"] >= MIN_GAMES
        lab[ok] = km.predict(((Fm.loc[ok, FEATS] - mu) / sd).values)
        assign[m] = lab
    A = pd.DataFrame(assign)
    trans = []
    for a, b in zip(SNAP[:-1], SNAP[1:]):
        both = A[a].notna() & A[b].notna() & (A[a] < K) & (A[b] < K)
        trans.append({"from": a, "to": b, "players clustered both months": f"{both.sum():,}",
                      "same cluster": f"{(A.loc[both, a] == A.loc[both, b]).mean():.1%}",
                      "ARI": f"{adjusted_rand_score(A.loc[both, a], A.loc[both, b]):.3f}"})
    # features for cohort rows
    d = load_base(SNAP)
    hp = hmap.loc[d["player"].values].values
    ho = hmap.loc[d["opponent"].values].values
    co, cp = np.full(len(d), K), np.full(len(d), K)
    no, npp = np.zeros(len(d)), np.zeros(len(d))
    for m in SNAP:
        s = d["month"].values == m
        no[s] = ngames[m].reindex(hp[s]).fillna(0).values
        npp[s] = ngames[m].reindex(ho[s]).fillna(0).values
        lab = A[m]
        co[s] = lab.reindex(hp[s]).fillna(K).values.astype(int)
        cp[s] = lab.reindex(ho[s]).fillna(K).values.astype(int)
    d["own_style"], d["opp_style"] = co, cp
    main_cols, pair_cols = [], []
    for a in range(K):  # level K ('few games') is the reference
        d[f"st_main_{a}"] = (co == a).astype(float) - (cp == a).astype(float)
        main_cols.append(f"st_main_{a}")
    for a in range(K + 1):
        for b in range(a + 1, K + 1):
            d[f"st_pair_{a}_{b}"] = ((co == a) & (cp == b)).astype(float) - ((co == b) & (cp == a)).astype(float)
            pair_cols.append(f"st_pair_{a}_{b}")
    d["own_logn"], d["opp_logn"] = np.log1p(no), np.log1p(npp)
    d["own_few"], d["opp_few"] = (co == K).astype(float), (cp == K).astype(float)
    blocks = [("D0 control: experience (log earlier games; fewer than 30 = not clustered), player and opponent",
               ["own_logn", "opp_logn", "own_few", "opp_few"]),
              ("D1 style main effects (my style minus opponent's)", main_cols),
              ("D2 style × style matchup (antisymmetric pair terms)", pair_cols)]
    preds, cf = rolling_fit(d, blocks, TESTS, FIT_FROM)
    md = ["# Play-style clusters: full tables (EXPLORATORY, 2017 dev)", "",
          f"Players clustered: {len(E):,} with >= {MIN_GAMES} study-pool games before {SNAP[0]}-01 (history months "
          f"{', '.join(m for m in months if m < SNAP[0])}). Mode {MODE}: snapshot dates {', '.join(SNAP)}; test {TESTS[0]} to {TESTS[-1]}. Choice of k (most stable; ties within 0.02 go to the larger k): **k = {K}**.", "",
          st.drop(columns="ari").to_markdown(index=False), "",
          "## Cluster centres (original units: shares, plies, share of time budget)", "",
          cent.round(3).to_markdown(), "", "## Stability of a player's cluster month to month", "",
          pd.DataFrame(trans).to_markdown(index=False), ""]
    te = d["month"].isin(TESTS).values
    md += [f"Test rows ({TESTS[0]} to {TESTS[-1]}): {te.sum():,}; rows where the player is clustered "
           f"{(co[te] < K).mean():.1%}, the opponent {(cp[te] < K).mean():.1%}, both {((co < K) & (cp < K))[te].mean():.1%}.", ""]
    for bc, P in preds.items():
        tab, per, V, dr = gains_table(d, P, blocks, TESTS, group_from=1,
                                     group_label="**style terms D1 + D2 together, on top of the experience control**")
        md += [f"## Baseline {bc.replace('p_', '')}", "", tab.to_markdown(index=False), "", per.to_markdown(index=False), ""]
        print(bc, "\n", tab.to_string(), flush=True)
    c = cf[(cf["base"] == "p_F2all") & cf["model"].str.startswith("D1")].groupby("pool").mean(numeric_only=True)
    md += ["## D1 weights per style (log-odds, my style minus opponent's; reference = 'few games'; mean over origins)", "",
           c[main_cols].round(4).to_markdown(), ""]
    # empirical matchup table: mean residual vs F2 by (own, opp) style, pooled test rows
    r = d["y"].values - d["p_F2all"].values
    tab = pd.DataFrame({"own": co, "opp": cp, "r": r})[te].groupby(["own", "opp"])["r"].agg(["mean", "count"])
    mt = (tab["mean"] * 100).round(2).unstack()
    md += ["## Mean score residual vs F2 (expected-score points), my style (rows) vs opponent's style (columns), test rows", "",
           mt.to_markdown(), ""]
    open(os.path.join(WT, "results", f"rep_style_tables_{MODE}.md"), "w").write("\n".join(md) + "\n")
    d[["player", "game_id", "own_logn", "opp_logn", "own_few", "opp_few"] + main_cols + pair_cols].to_parquet(
        os.path.join(REP, f"style_rows_{MODE}.parquet"), index=False)
    cent.to_csv(os.path.join(REP, f"style_centres_{MODE}.csv"))
    json.dump({"K": K, "mu": mu.to_dict(), "sd": sd.to_dict()}, open(os.path.join(REP, f"style_meta_{MODE}.json"), "w"))
    print(f"done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
